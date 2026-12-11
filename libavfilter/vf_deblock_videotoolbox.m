/*
 * Copyright (c) 2018 Paul B Mahol
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 * Copyright (c) 2026 Michael Connelly
 *
 * Deblocking for VideoToolbox frames using Metal compute.
 *
 * A GPU twin of vf_deblock.c: the same options, defaults and output, on
 * VideoToolbox frames. The filter plumbing follows vf_bwdif_videotoolbox.m,
 * which follows vf_yadif_videotoolbox.m.
 *
 * Changes from vf_deblock.c: runs on the GPU; adds named presets for the
 * settings vf_deblock's documentation gives as examples; adds algo (which of
 * two equivalent GPU schedules to use) and fuse (one dispatch for both planes
 * of a two-plane format). Two-plane formats (nv12, p010, ...) are filtered as
 * vf_deblock filters the matching three-plane format.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include "filters.h"
#include "video.h"
#include "metal/utils.h"
#include "libavutil/avassert.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include <assert.h>

extern const unsigned char ff_vf_deblock_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_deblock_videotoolbox_metallib_len;

enum FilterType { WEAK, STRONG, NB_FILTER };

/* vf_deblock's default, and the settings its documentation gives as examples
 * (doc/filters.texi, "deblock", Examples), by name. */
enum DeblockPreset {
    PRESET_DEFAULT,
    PRESET_WEAK4,
    PRESET_STRONG4,
    PRESET_STRONG4_LUMA,
    PRESET_STRONG4_CHROMA,
    NB_PRESETS,
};

static const struct {
    int filter, block;
    float alpha, beta, gamma, delta;
    int planes;
} presets[NB_PRESETS] = {
    [PRESET_DEFAULT]        = { STRONG, 8, .098f, .05f, .05f, .05f, 15 },
    [PRESET_WEAK4]          = { WEAK,   4, .098f, .05f, .05f, .05f, 15 },
    [PRESET_STRONG4]        = { STRONG, 4, .12f,  .07f, .06f, .05f, 15 },
    [PRESET_STRONG4_LUMA]   = { STRONG, 4, .12f,  .07f, .06f, .05f,  1 },
    [PRESET_STRONG4_CHROMA] = { STRONG, 4, .12f,  .07f, .06f, .05f,  6 },
};

enum Algo { ALGO_AUTO, ALGO_PARALLEL, ALGO_WAVEFRONT };

#define MAX_PLANES 3
#define MAX_LANES  3

/* Work buffer orders: raster, or the wavefront order of deblock_wave_tiles. */
enum Order { RASTER, WAVE_ORDER, NB_ORDERS };

/* deblock_wave_tiles is built for these block sizes. In wavefront order a
 * component takes whole tiles, up to block - 1 samples more in each direction
 * than the plane, so every component gets that much room whatever the block. */
#define TILES_MIN_BLOCK 4
#define TILES_MAX_BLOCK 5
#define WORK_PAD (TILES_MAX_BLOCK - 1)

// Must match struct deblockParams in metal/vf_deblock_videotoolbox.metal.
struct mtlDeblockParams {
    int32_t  width;
    int32_t  height;
    int32_t  block;
    int32_t  ncomp;
    int32_t  comp_mask;
    int32_t  nb_hedges;
    int32_t  nb_vedges;
    int32_t  ath, bth, gth, dth;
    int32_t  maxv;
    int32_t  shift;
    uint32_t offset[2];
};

// Must match struct deblockLane.
struct mtlDeblockLane {
    uint32_t offset;
    int32_t  width;
    int32_t  height;
    int32_t  nb_hedges;
    int32_t  nb_vedges;
};

typedef struct DeblockVTHead {
    const AVClass *class;

    /* Options. -1 means "from the preset". */
    int   preset;
    int   filter;
    int   block;
    float alpha, beta, gamma, delta;
    int   planes;
    int   algo;
    int   fuse;

    /* Resolved from the preset and the options. */
    int   r_filter;
    int   r_block;
    float r_alpha, r_beta, r_gamma, r_delta;
    int   r_planes;
    int   wavefront;
    int   tiles;       // wavefront at block 4 or 5: deblock_wave_tiles, wavefront order

    AVBufferRef *device_ref;
    AVBufferRef *input_frames_ref;
    const AVPixFmtDescriptor *desc;
    int nb_planes;
    int fused;
    int passthrough;
    int ath, bth, gth, dth, max;

    struct mtlDeblockParams params[MAX_PLANES];
    int32_t hcols[MAX_PLANES];   // columns outside every strip
    struct mtlDeblockLane lanes[MAX_LANES];
    int nb_lanes;
    size_t work_samples;
} DeblockVTHead;

typedef struct API_AVAILABLE(macos(10.12), ios(10.0)) DeblockVTContext {
    DeblockVTHead h;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    id<MTLBuffer> mtlWork;
    // [order]: raster, wavefront
    id<MTLComputePipelineState> mtlLoad[NB_ORDERS];
    id<MTLComputePipelineState> mtlStore[NB_ORDERS];
    id<MTLComputePipelineState> mtlLoadFused[NB_ORDERS];
    id<MTLComputePipelineState> mtlStoreFused[NB_ORDERS];
    // [filter]: weak, strong
    id<MTLComputePipelineState> mtlStrips[NB_FILTER];
    id<MTLComputePipelineState> mtlHCols[NB_FILTER];
    id<MTLComputePipelineState> mtlWave[NB_FILTER];
    // [filter][block - TILES_MIN_BLOCK]
    id<MTLComputePipelineState> mtlWaveTiles[NB_FILTER][TILES_MAX_BLOCK - TILES_MIN_BLOCK + 1];

    CVMetalTextureCacheRef textureCache;

    // The texture format of each plane, chosen in config_output.
    MTLPixelFormat plane_format[MAX_PLANES];
} DeblockVTContext API_AVAILABLE(macos(10.12), ios(10.0));

// Using sizeof(DeblockVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in deblock_videotoolbox_init behind a check)
#define DEBLOCK_VT_CTX_SIZE (sizeof(DeblockVTHead) + \
                             sizeof(void*) * (5 + 4 * NB_ORDERS + 3 * NB_FILTER + \
                                              NB_FILTER * (TILES_MAX_BLOCK - TILES_MIN_BLOCK + 1)) + \
                             sizeof(NSUInteger) * MAX_PLANES)

/* A plane as the kernels see it: its texel layout and which of vf_deblock's
 * planes (components) its samples are. */
typedef struct PlaneLayout {
    int pixel_size;
    int channels;
    int shift;
    int comp_index[2];
    int w, h;
} PlaneLayout;

static void plane_layout(const AVPixFmtDescriptor *desc, int plane, int w, int h, PlaneLayout *pl)
{
    memset(pl, 0, sizeof(*pl));
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *comp = &desc->comp[i];
        int ch;
        if (comp->plane != plane)
            continue;
        pl->pixel_size = (comp->depth + comp->shift + 7) / 8;
        pl->channels   = comp->step / pl->pixel_size;
        pl->shift      = comp->shift;
        ch = comp->offset / pl->pixel_size;
        if (ch < 2)
            pl->comp_index[ch] = i;
        pl->w = i == 1 || i == 2 ? AV_CEIL_RSHIFT(w, desc->log2_chroma_w) : w;
        pl->h = i == 1 || i == 2 ? AV_CEIL_RSHIFT(h, desc->log2_chroma_h) : h;
    }
}

static MTLPixelFormat plane_format(const PlaneLayout *pl) API_AVAILABLE(macos(10.12), ios(10.0))
{
    if (pl->pixel_size == 1)
        return pl->channels == 1 ? MTLPixelFormatR8Uint : MTLPixelFormatRG8Uint;
    return pl->channels == 1 ? MTLPixelFormatR16Uint : MTLPixelFormatRG16Uint;
}

/* What the kernels can read and write: planar YUV, at most two samples per
 * texel, samples of up to 16 bits in 8- or 16-bit containers, no alpha. */
static int check_format(AVFilterContext *ctx, const AVPixFmtDescriptor *desc)
{
    if (!desc || !(desc->flags & AV_PIX_FMT_FLAG_PLANAR) ||
        (desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA | AV_PIX_FMT_FLAG_HWACCEL |
                        AV_PIX_FMT_FLAG_BITSTREAM)) ||
        desc->nb_components != 3) {
        av_log(ctx, AV_LOG_ERROR, "Input format %s is not planar YUV, which is not supported\n",
               desc ? desc->name : "unknown");
        return AVERROR(ENOSYS);
    }
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *comp = &desc->comp[i];
        int pixel_size = (comp->depth + comp->shift + 7) / 8;
        if (comp->depth > 16 || pixel_size < 1 || pixel_size > 2 ||
            (comp->shift && comp->depth + comp->shift != pixel_size * 8) ||
            comp->step / pixel_size > 2 || comp->depth != desc->comp[0].depth) {
            av_log(ctx, AV_LOG_ERROR, "Input format %s is not supported\n", desc->name);
            return AVERROR(ENOSYS);
        }
    }
    return 0;
}

/* The preset, then every option set explicitly. Thresholds as vf_deblock's
 * config_output computes them: float times the maximum, truncated. Values
 * vf_deblock's options refuse are refused here too; -1 is the only value
 * outside its ranges, and means "from the preset". Nothing is written unless
 * everything resolves. */
static int resolve(AVFilterContext *ctx)
{
    DeblockVTHead *h = ctx->priv;
    const int p = h->preset;
    const float opt[4] = { h->alpha, h->beta, h->gamma, h->delta };
    static const char *const names[4] = { "alpha", "beta", "gamma", "delta" };
    const int filter = h->filter >= 0 ? h->filter : presets[p].filter;
    const int block  = h->block  >= 0 ? h->block  : presets[p].block;
    const int planes = h->planes >= 0 ? h->planes : presets[p].planes;
    float th[4];

    for (int i = 0; i < 4; i++) {
        if (opt[i] < 0 && opt[i] != -1) {
            av_log(ctx, AV_LOG_ERROR, "%s %g is out of range [0 - 1] (or -1 for the preset's)\n",
                   names[i], opt[i]);
            return AVERROR(EINVAL);
        }
    }
    th[0] = h->alpha >= 0 ? h->alpha : presets[p].alpha;
    th[1] = h->beta  >= 0 ? h->beta  : presets[p].beta;
    th[2] = h->gamma >= 0 ? h->gamma : presets[p].gamma;
    th[3] = h->delta >= 0 ? h->delta : presets[p].delta;
    if (block < 4) {
        av_log(ctx, AV_LOG_ERROR, "block %d is out of range [4 - 512] (or -1 for the preset's)\n", block);
        return AVERROR(EINVAL);
    }

    /* The strong filter touches 3 samples on each side of an edge, the weak one
     * 2. When neighboring edges of one direction can touch the same sample,
     * only the wavefront keeps vf_deblock's result. */
    {
        const int span = filter == STRONG ? 6 : 4;
        const int overlap = block < span;
        if (h->algo == ALGO_PARALLEL && overlap) {
            av_log(ctx, AV_LOG_ERROR, "algo=parallel needs block >= %d with the %s filter; "
                   "it would not match vf_deblock\n", span, filter == STRONG ? "strong" : "weak");
            return AVERROR(EINVAL);
        }
        h->wavefront = h->algo == ALGO_WAVEFRONT || (h->algo == ALGO_AUTO && overlap);
        h->tiles = h->wavefront && block >= TILES_MIN_BLOCK && block <= TILES_MAX_BLOCK;
    }

    h->r_filter = filter;
    h->r_block  = block;
    h->r_alpha  = th[0];
    h->r_beta   = th[1];
    h->r_gamma  = th[2];
    h->r_delta  = th[3];
    h->r_planes = planes;

    av_log(ctx, AV_LOG_VERBOSE, "filter=%s block=%d alpha=%g beta=%g gamma=%g delta=%g planes=%d, %s\n",
           h->r_filter == STRONG ? "strong" : "weak", h->r_block, h->r_alpha, h->r_beta,
           h->r_gamma, h->r_delta, h->r_planes,
           h->tiles ? "wavefront, a tile per thread" : h->wavefront ? "wavefront" : "parallel");
    return 0;
}

/* Everything that depends on the frame size and the resolved options. */
static void setup_planes(AVFilterContext *ctx, int w, int hgt)
{
    DeblockVTHead *h = ctx->priv;
    const int depth = h->desc->comp[0].depth;
    const int B = h->r_block;
    const int R = h->r_filter == STRONG ? 2 : 1;
    const int L = R + 1;
    size_t offset = 0;
    int any = 0;

    h->max = (1 << depth) - 1;
    h->ath = h->r_alpha * h->max;
    h->bth = h->r_beta  * h->max;
    h->gth = h->r_gamma * h->max;
    h->dth = h->r_delta * h->max;
    h->nb_lanes = 0;

    for (int i = 0; i < h->nb_planes; i++) {
        struct mtlDeblockParams *p = &h->params[i];
        PlaneLayout pl;
        int nh = 0, nv = 0;

        plane_layout(h->desc, i, w, hgt, &pl);
        // The horizontal edges vf_deblock filters, and its vertical edges that stay inside
        // the plane.
        for (int y = B; y < pl.h - B; y += B)
            nh++;
        for (int x = B; x + R < pl.w; x += B)
            nv++;

        memset(p, 0, sizeof(*p));
        p->width     = pl.w;
        p->height    = pl.h;
        p->block     = B;
        p->ncomp     = pl.channels;
        p->nb_hedges = nh;
        p->nb_vedges = nv;
        p->ath = h->ath; p->bth = h->bth; p->gth = h->gth; p->dth = h->dth;
        p->maxv      = h->max;
        p->shift     = pl.shift;
        // hcols_x() in the kernels lists these columns in order.
        h->hcols[i]  = nv ? (B - L) + (nv - 1) * (B - 2 * L) + (pl.w - (nv * B + L)) : pl.w;
        for (int c = 0; c < pl.channels; c++) {
            p->offset[c] = offset;
            if ((h->r_planes >> pl.comp_index[c]) & 1) {
                p->comp_mask |= 1 << c;
                h->lanes[h->nb_lanes++] = (struct mtlDeblockLane){ offset, pl.w, pl.h, nh, nv };
            }
            // The same offsets in either order, so a command can change the block size.
            offset += (size_t)(pl.w + WORK_PAD) * (pl.h + WORK_PAD);
        }
        if (p->comp_mask && pl.w % B && pl.w % B <= R)
            av_log(ctx, AV_LOG_VERBOSE, "Plane %d: width %d leaves %d column(s) after the last "
                   "vertical edge; vf_deblock reads past the row there, this filter skips that edge\n",
                   i, pl.w, pl.w % B);
        any |= p->comp_mask;
    }
    h->work_samples = offset;

    /* vf_deblock changes nothing when a test can never pass. */
    h->passthrough = !any || h->ath <= 0 || h->bth <= 0 || h->gth <= 0 ||
                     (h->r_filter == STRONG && h->dth <= 0);
}

/*
 * Encodes the deblock of one frame into encoder. This is the whole of the GPU
 * work, kept apart from the submission so that a caller which chains several
 * Metal filters into one command buffer can call it with its own encoder.
 * The encoder must execute its dispatches in order (MTLDispatchTypeSerial).
 * dst[plane] and src[plane] are the planes' textures.
 */
static void encode_frame(AVFilterContext *ctx, id<MTLComputeCommandEncoder> encoder,
                         id<MTLTexture> dst[MAX_PLANES], id<MTLTexture> src[MAX_PLANES])
                         API_AVAILABLE(macos(10.12), ios(10.0))
{
    DeblockVTContext *s = ctx->priv;
    DeblockVTHead *h = &s->h;
    const int f = h->r_filter;
    const int o = h->tiles ? WAVE_ORDER : RASTER;
    const struct mtlDeblockParams *p = h->params;
    const uint32_t sub[2] = { 1u << h->desc->log2_chroma_w, 1u << h->desc->log2_chroma_h };

    [encoder setBuffer:s->mtlWork offset:0 atIndex:0];

    // Source planes into the work buffer.
    if (h->fused) {
        [encoder setTexture:src[0] atIndex:0];
        [encoder setTexture:src[1] atIndex:1];
        [encoder setBytes:&p[0] length:sizeof(p[0]) atIndex:1];
        [encoder setBytes:&p[1] length:sizeof(p[1]) atIndex:2];
        [encoder setBytes:sub length:sizeof(sub) atIndex:3];
        ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlLoadFused[o], encoder,
                                          p[1].width, p[1].height);
    } else {
        for (int i = 0; i < h->nb_planes; i++) {
            [encoder setTexture:src[i] atIndex:0];
            [encoder setBytes:&p[i] length:sizeof(p[i]) atIndex:1];
            ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlLoad[o], encoder,
                                              p[i].width, p[i].height);
        }
    }

    // The edges, in place.
    if (h->wavefront) {
        if (h->nb_lanes) {
            id<MTLComputePipelineState> wave = h->tiles ? s->mtlWaveTiles[f][h->r_block - TILES_MIN_BLOCK]
                                                        : s->mtlWave[f];
            NSUInteger threads = FFMIN(wave.maxTotalThreadsPerThreadgroup, 1024);
            [encoder setComputePipelineState:wave];
            [encoder setBytes:&p[0] length:sizeof(p[0]) atIndex:1];
            [encoder setBytes:h->lanes length:sizeof(h->lanes[0]) * h->nb_lanes atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(h->nb_lanes, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
    } else {
        for (int i = 0; i < h->nb_planes; i++) {
            if (!p[i].comp_mask)
                continue;
            [encoder setBytes:&p[i] length:sizeof(p[i]) atIndex:1];
            if (p[i].nb_vedges)
                // One SIMD group per strip; the helper's threadgroups are one SIMD group wide.
                ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlStrips[f], encoder,
                                                  p[i].nb_vedges * s->mtlStrips[f].threadExecutionWidth,
                                                  p[i].ncomp);
            if (p[i].nb_hedges && h->hcols[i] > 0) {
                [encoder setBytes:&h->hcols[i] length:sizeof(h->hcols[i]) atIndex:2];
                ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlHCols[f], encoder,
                                                  h->hcols[i], p[i].nb_hedges * p[i].ncomp);
            }
        }
    }

    // Work buffer into the destination planes.
    if (h->fused) {
        [encoder setTexture:dst[0] atIndex:0];
        [encoder setTexture:dst[1] atIndex:1];
        [encoder setBytes:&p[0] length:sizeof(p[0]) atIndex:1];
        [encoder setBytes:&p[1] length:sizeof(p[1]) atIndex:2];
        [encoder setBytes:sub length:sizeof(sub) atIndex:3];
        ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlStoreFused[o], encoder,
                                          p[1].width, p[1].height);
    } else {
        for (int i = 0; i < h->nb_planes; i++) {
            [encoder setTexture:dst[i] atIndex:0];
            [encoder setBytes:&p[i] length:sizeof(p[i]) atIndex:1];
            ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlStore[o], encoder,
                                              p[i].width, p[i].height);
        }
    }
}

static int do_filter_frame(AVFilterLink *inlink, AVFrame *in) API_AVAILABLE(macos(10.12), ios(10.0))
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    DeblockVTContext *s = ctx->priv;
    DeblockVTHead *h = &s->h;
    CVMetalTextureRef cvtex[2 * MAX_PLANES] = { NULL };
    id<MTLTexture> dst[MAX_PLANES] = { nil }, src[MAX_PLANES] = { nil };
    AVFrame *out = NULL;
    int ret = 0;

    if (h->passthrough)
        return ff_filter_frame(outlink, in);

    out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;

    for (int i = 0; i < h->nb_planes; i++) {
        cvtex[2 * i]     = ff_metal_texture_from_pixbuf(ctx, s->textureCache,
                                                        (CVPixelBufferRef)out->data[3], i,
                                                        s->plane_format[i]);
        cvtex[2 * i + 1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache,
                                                        (CVPixelBufferRef)in->data[3], i,
                                                        s->plane_format[i]);
        // The helper has logged the failure.
        if (!cvtex[2 * i] || !cvtex[2 * i + 1]) {
            ret = AVERROR_EXTERNAL;
            goto fail;
        }
        dst[i] = CVMetalTextureGetTexture(cvtex[2 * i]);
        src[i] = CVMetalTextureGetTexture(cvtex[2 * i + 1]);
    }

    // commandBuffer and computeCommandEncoder return autoreleased (+0) objects and
    // this file is built without ARC, so the pool pop is their only release.
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = s->mtlQueue.commandBuffer;
        id<MTLComputeCommandEncoder> encoder = buffer.computeCommandEncoder;
        if (!buffer || !encoder) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command buffer or encoder\n");
            ret = AVERROR_EXTERNAL;
        } else {
            encode_frame(ctx, encoder, dst, src);
            [encoder endEncoding];
            [buffer commit];
            [buffer waitUntilCompleted];
            if (buffer.status == MTLCommandBufferStatusError) {
                av_log(ctx, AV_LOG_ERROR, "Metal command buffer failed: %s\n",
                       buffer.error.description.UTF8String);
                ret = AVERROR_EXTERNAL;
            }
        }
    }
    if (ret < 0)
        goto fail;

    // The pool hands out the same pixel buffer again, and propagation only adds
    // keys, so an earlier frame's color tags would survive on an untagged one.
    CVBufferRemoveAllAttachments((CVPixelBufferRef)out->data[3]);
    CVBufferPropagateAttachments((CVPixelBufferRef)in->data[3], (CVPixelBufferRef)out->data[3]);

    for (int i = 0; i < 2 * MAX_PLANES; i++)
        if (cvtex[i])
            CFRelease(cvtex[i]);
    av_frame_free(&in);
    return ff_filter_frame(outlink, out);

fail:
    for (int i = 0; i < 2 * MAX_PLANES; i++)
        if (cvtex[i])
            CFRelease(cvtex[i]);
    av_frame_free(&in);
    av_frame_free(&out);
    return ret;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        return do_filter_frame(inlink, in);
    } else {
        av_frame_free(&in);
        return AVERROR(ENOSYS);
    }
}

static av_cold void do_uninit(AVFilterContext *ctx) API_AVAILABLE(macos(10.12), ios(10.0))
{
    DeblockVTContext *s = ctx->priv;

    av_buffer_unref(&s->h.device_ref);
    av_buffer_unref(&s->h.input_frames_ref);

    for (int o = 0; o < NB_ORDERS; o++) {
        ff_objc_release(&s->mtlLoad[o]);
        ff_objc_release(&s->mtlStore[o]);
        ff_objc_release(&s->mtlLoadFused[o]);
        ff_objc_release(&s->mtlStoreFused[o]);
    }
    for (int f = 0; f < NB_FILTER; f++) {
        ff_objc_release(&s->mtlStrips[f]);
        ff_objc_release(&s->mtlHCols[f]);
        ff_objc_release(&s->mtlWave[f]);
        for (int b = 0; b <= TILES_MAX_BLOCK - TILES_MIN_BLOCK; b++)
            ff_objc_release(&s->mtlWaveTiles[f][b]);
    }
    ff_objc_release(&s->mtlWork);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}

static av_cold void deblock_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        do_uninit(ctx);
    }
}

/* Every pipeline sets all three function constants; a kernel reads the ones it uses. */
static id<MTLComputePipelineState> make_pipeline(AVFilterContext *ctx, NSString *name, int filter,
                                                 int block, int order)
    API_AVAILABLE(macos(10.12), ios(10.0))
{
    DeblockVTContext *s = ctx->priv;
    MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLFunction> function;
    NSError *err = nil;
    bool strong = filter == STRONG;
    bool wave_order = order == WAVE_ORDER;
    int32_t blk = block;

    [values setConstantValue:&strong type:MTLDataTypeBool atIndex:0];
    [values setConstantValue:&blk type:MTLDataTypeInt atIndex:1];
    [values setConstantValue:&wave_order type:MTLDataTypeBool atIndex:2];
    function = [s->mtlLibrary newFunctionWithName:name constantValues:values error:&err];
    [values release];
    if (!function) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal function %s: %s\n", name.UTF8String,
               err ? err.description.UTF8String : "unknown error");
        return nil;
    }
    pipeline = [s->mtlDevice newComputePipelineStateWithFunction:function error:&err];
    [function release];
    if (!pipeline)
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal compute pipeline: %s\n",
               err ? err.description.UTF8String : "unknown error");
    return pipeline;
}

static av_cold int do_init(AVFilterContext *ctx) API_AVAILABLE(macos(10.12), ios(10.0))
{
    DeblockVTContext *s = ctx->priv;
    NSError *err = nil;
    CVReturn ret;
    int r;

    if ((r = resolve(ctx)) < 0)
        return r;

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_deblock_videotoolbox_metallib_data,
        ff_vf_deblock_videotoolbox_metallib_len,
        nil,
        nil);
    s->mtlLibrary = [s->mtlDevice newLibraryWithData:libData error:&err];
    dispatch_release(libData);
    libData = nil;
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to load Metal library: %s\n", err.description.UTF8String);
        goto fail;
    }

    for (int o = 0; o < NB_ORDERS; o++) {
        s->mtlLoad[o]       = make_pipeline(ctx, @"deblock_load", STRONG, 0, o);
        s->mtlStore[o]      = make_pipeline(ctx, @"deblock_store", STRONG, 0, o);
        s->mtlLoadFused[o]  = make_pipeline(ctx, @"deblock_load_fused", STRONG, 0, o);
        s->mtlStoreFused[o] = make_pipeline(ctx, @"deblock_store_fused", STRONG, 0, o);
        if (!s->mtlLoad[o] || !s->mtlStore[o] || !s->mtlLoadFused[o] || !s->mtlStoreFused[o])
            goto fail;
    }
    // Both filters and both tile sizes, so that a runtime command can switch between them.
    for (int f = 0; f < NB_FILTER; f++) {
        s->mtlStrips[f] = make_pipeline(ctx, @"deblock_strips", f, 0, RASTER);
        s->mtlHCols[f]  = make_pipeline(ctx, @"deblock_hcols", f, 0, RASTER);
        s->mtlWave[f]   = make_pipeline(ctx, @"deblock_wave", f, 0, RASTER);
        if (!s->mtlStrips[f] || !s->mtlHCols[f] || !s->mtlWave[f])
            goto fail;
        for (int b = 0; b <= TILES_MAX_BLOCK - TILES_MIN_BLOCK; b++) {
            s->mtlWaveTiles[f][b] = make_pipeline(ctx, @"deblock_wave_tiles", f, TILES_MIN_BLOCK + b, WAVE_ORDER);
            if (!s->mtlWaveTiles[f][b])
                goto fail;
        }
    }

    s->mtlQueue = s->mtlDevice.newCommandQueue;
    if (!s->mtlQueue) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command queue!\n");
        goto fail;
    }

    ret = CVMetalTextureCacheCreate(NULL, NULL, s->mtlDevice, NULL, &s->textureCache);
    if (ret != kCVReturnSuccess) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create CVMetalTextureCache: %d\n", ret);
        goto fail;
    }

    return 0;
fail:
    deblock_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int deblock_videotoolbox_init(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        // Ensure we calculated DEBLOCK_VT_CTX_SIZE correctly
        static_assert(DEBLOCK_VT_CTX_SIZE == sizeof(DeblockVTContext), "Incorrect DEBLOCK_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "Metal is not available on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int config_input(AVFilterLink *inlink)
{
    FilterLink *l = ff_filter_link(inlink);
    AVFilterContext *ctx = inlink->dst;
    DeblockVTHead *h = ctx->priv;

    if (!l->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "A hardware frames reference is "
               "required to associate the processing device.\n");
        return AVERROR(EINVAL);
    }

    av_buffer_unref(&h->input_frames_ref);
    h->input_frames_ref = av_buffer_ref(l->hw_frames_ctx);
    if (!h->input_frames_ref)
        return AVERROR(ENOMEM);

    return 0;
}

static int do_config_output(AVFilterLink *outlink) API_AVAILABLE(macos(10.12), ios(10.0))
{
    FilterLink *l = ff_filter_link(outlink);
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    DeblockVTContext *s = ctx->priv;
    DeblockVTHead *h = &s->h;
    AVHWFramesContext *in_frames = (AVHWFramesContext *)h->input_frames_ref->data;
    AVHWFramesContext *out_frames;
    int ret;

    h->desc = av_pix_fmt_desc_get(in_frames->sw_format);
    // Refuse what the kernels cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    if ((ret = check_format(ctx, h->desc)) < 0)
        return ret;
    h->nb_planes = av_pix_fmt_count_planes(in_frames->sw_format);
    h->fused = h->nb_planes == 2 && h->fuse == 1;
    for (int i = 0; i < h->nb_planes; i++) {
        PlaneLayout pl;
        plane_layout(h->desc, i, inlink->w, inlink->h, &pl);
        s->plane_format[i] = plane_format(&pl);
    }

    setup_planes(ctx, inlink->w, inlink->h);

    if (h->passthrough) {
        av_log(ctx, AV_LOG_VERBOSE, "Nothing to filter, frames pass through\n");
        av_buffer_unref(&l->hw_frames_ctx);
        l->hw_frames_ctx = av_buffer_ref(h->input_frames_ref);
        return l->hw_frames_ctx ? 0 : AVERROR(ENOMEM);
    }

    ff_objc_release(&s->mtlWork);
    s->mtlWork = [s->mtlDevice newBufferWithLength:h->work_samples * sizeof(uint16_t)
                                           options:MTLResourceStorageModePrivate];
    if (!s->mtlWork) {
        av_log(ctx, AV_LOG_ERROR, "Failed to allocate the Metal work buffer\n");
        return AVERROR(ENOMEM);
    }

    av_buffer_unref(&h->device_ref);
    h->device_ref = av_buffer_ref(in_frames->device_ref);
    if (!h->device_ref)
        return AVERROR(ENOMEM);

    av_buffer_unref(&l->hw_frames_ctx);
    l->hw_frames_ctx = av_hwframe_ctx_alloc(h->device_ref);
    if (!l->hw_frames_ctx)
        return AVERROR(ENOMEM);

    out_frames = (AVHWFramesContext *)l->hw_frames_ctx->data;
    out_frames->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_frames->sw_format = in_frames->sw_format;
    out_frames->width     = inlink->w;
    out_frames->height    = inlink->h;
    // The range picks the pool's pixel format (420v or 420f), so fall back
    // to the negotiated one when the input frames context leaves it open.
    ((AVVTFramesContext *)out_frames->hwctx)->color_range = ((AVVTFramesContext *)in_frames->hwctx)->color_range;
    if (((AVVTFramesContext *)out_frames->hwctx)->color_range == AVCOL_RANGE_UNSPECIFIED)
        ((AVVTFramesContext *)out_frames->hwctx)->color_range = inlink->color_range;

    ret = ff_filter_init_hw_frames(ctx, outlink, 10);
    if (ret < 0)
        return ret;

    ret = av_hwframe_ctx_init(l->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to initialise VideoToolbox frame "
               "context for output: %d\n", ret);
        return ret;
    }

    av_log(ctx, AV_LOG_VERBOSE, "%s, %d plane(s), %d lane(s), %s\n", h->desc->name,
           h->nb_planes, h->nb_lanes, h->fused ? "one dispatch for both planes" : "one dispatch per plane");
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    if (@available(macOS 10.12, iOS 10.0, *))
        return do_config_output(outlink);
    return AVERROR(ENOSYS);
}

/* As vf_deblock, every option can change at run time. The frame pool and the
 * work buffer do not depend on the options. A command that leaves nothing to
 * filter keeps the kernels running, since their output then equals the input,
 * as vf_deblock's does. The other way round, a filter configured to pass
 * frames through has no output pool, so a command that would make it filter
 * is refused. A refused command changes nothing: ff_filter_process_command
 * has already stored the new value, so the options and everything resolved
 * from them are put back. */
static int process_command(AVFilterContext *ctx, const char *cmd, const char *args,
                           char *res, int res_len, int flags)
{
    DeblockVTHead *h = ctx->priv;
    AVFilterLink *inlink = ctx->inputs[0];
    // Nothing below allocates or frees, so a copy is a complete snapshot.
    const DeblockVTHead saved = *h;
    int ret;

    ret = ff_filter_process_command(ctx, cmd, args, res, res_len, flags);
    if (ret < 0)
        return ret;
    if ((ret = resolve(ctx)) < 0)
        goto refuse;
    if (!h->desc)
        return 0;
    setup_planes(ctx, inlink->w, inlink->h);
    if (saved.passthrough && !h->passthrough) {
        av_log(ctx, AV_LOG_ERROR, "This filter was configured to pass frames through; "
               "a command cannot make it filter\n");
        ret = AVERROR(ENOSYS);
        goto refuse;
    }
    h->passthrough = saved.passthrough;
    return 0;

refuse:
    *h = saved;
    return ret;
}

#define OFFSET(x) offsetof(DeblockVTHead, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM
#define RFLAGS FLAGS|AV_OPT_FLAG_RUNTIME_PARAM
#define CONST(name, help, val, u) { name, help, 0, AV_OPT_TYPE_CONST, {.i64=val}, INT_MIN, INT_MAX, FLAGS, .unit = u }

static const AVOption deblock_videotoolbox_options[] = {
    { "preset", "settings to start from; options set explicitly override them", OFFSET(preset),
      AV_OPT_TYPE_INT, {.i64 = PRESET_DEFAULT}, 0, NB_PRESETS - 1, FLAGS, .unit = "preset" },
    CONST("default",        "vf_deblock's defaults: strong, block 8",                    PRESET_DEFAULT,        "preset"),
    CONST("weak4",          "weak, block 4",                                             PRESET_WEAK4,          "preset"),
    CONST("strong4",        "strong, block 4, alpha .12 beta .07 gamma .06 delta .05",   PRESET_STRONG4,        "preset"),
    CONST("strong4_luma",   "as strong4, first plane only",                              PRESET_STRONG4_LUMA,   "preset"),
    CONST("strong4_chroma", "as strong4, second and third planes only",                  PRESET_STRONG4_CHROMA, "preset"),
    { "filter", "set type of filter (-1: from the preset)", OFFSET(filter),
      AV_OPT_TYPE_INT, {.i64 = -1}, -1, 1, RFLAGS, .unit = "filter" },
    { "weak",   0, 0, AV_OPT_TYPE_CONST, {.i64 = WEAK},   0, 0, RFLAGS, .unit = "filter" },
    { "strong", 0, 0, AV_OPT_TYPE_CONST, {.i64 = STRONG}, 0, 0, RFLAGS, .unit = "filter" },
    { "block",  "set size of block (-1: from the preset)", OFFSET(block),
      AV_OPT_TYPE_INT,   {.i64 = -1}, -1, 512, RFLAGS },
    { "alpha",  "set 1st detection threshold (-1: from the preset)", OFFSET(alpha),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1, RFLAGS },
    { "beta",   "set 2nd detection threshold (-1: from the preset)", OFFSET(beta),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1, RFLAGS },
    { "gamma",  "set 3rd detection threshold (-1: from the preset)", OFFSET(gamma),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1, RFLAGS },
    { "delta",  "set 4th detection threshold (-1: from the preset)", OFFSET(delta),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1, RFLAGS },
    { "planes", "set planes to filter (-1: from the preset)", OFFSET(planes),
      AV_OPT_TYPE_INT,   {.i64 = -1}, -1, 15, RFLAGS },
    { "algo",   "GPU schedule; both give vf_deblock's output", OFFSET(algo),
      AV_OPT_TYPE_INT,   {.i64 = ALGO_AUTO}, 0, ALGO_WAVEFRONT, RFLAGS, .unit = "algo" },
    { "auto",      "parallel when the filter allows it, else wavefront", 0, AV_OPT_TYPE_CONST, {.i64 = ALGO_AUTO},      0, 0, RFLAGS, .unit = "algo" },
    { "parallel",  "one thread per vertical edge, in parallel",                        0, AV_OPT_TYPE_CONST, {.i64 = ALGO_PARALLEL},  0, 0, RFLAGS, .unit = "algo" },
    { "wavefront", "vf_deblock's order, one threadgroup per component",  0, AV_OPT_TYPE_CONST, {.i64 = ALGO_WAVEFRONT}, 0, 0, RFLAGS, .unit = "algo" },
    { "fuse",   "load and store both planes of a two-plane format in one dispatch", OFFSET(fuse),
      AV_OPT_TYPE_BOOL,  {.i64 = 0}, 0, 1, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(deblock_videotoolbox);

static const AVFilterPad deblock_videotoolbox_inputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .filter_frame  = filter_frame,
        .config_props  = config_input,
    },
};

static const AVFilterPad deblock_videotoolbox_outputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .config_props  = config_output,
    },
};

const FFFilter ff_vf_deblock_videotoolbox = {
    .p.name          = "deblock_videotoolbox",
    .p.description   = NULL_IF_CONFIG_SMALL("Deblock VideoToolbox frames using Metal compute"),
    .p.priv_class    = &deblock_videotoolbox_class,
    .priv_size       = DEBLOCK_VT_CTX_SIZE,
    .init            = deblock_videotoolbox_init,
    .uninit          = deblock_videotoolbox_uninit,
    .process_command = process_command,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(deblock_videotoolbox_inputs),
    FILTER_OUTPUTS(deblock_videotoolbox_outputs),
    .flags_internal  = FF_FILTER_FLAG_HWFRAME_AWARE,
};

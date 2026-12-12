/*
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 * Copyright (c) 2026 Michael Connelly
 *
 * Dither for VideoToolbox frames, using Metal compute.
 *
 * Reduces a frame to a lower bit depth (P010 to NV12, P216 to P210, ...) with
 * libplacebo's dither: pl_shader_dither in src/shaders/dithering.c, by Niklas
 * Haas and the libplacebo contributors, LGPL-2.1-or-later, read at libplacebo
 * commit cb1ad12c. The options are vf_libplacebo's dither options, with the
 * same names, values and defaults, plus libplacebo's three render presets. The
 * blue noise matrix comes from dither_noise.c. The Metal setup, texture
 * mapping and the one command buffer per frame follow vf_bwdif_videotoolbox.m,
 * which follows vf_yadif_videotoolbox.m.
 *
 * The kernel works on integer code values, so every output sample is defined
 * exactly and can be checked against a CPU reference.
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

#include "dither_noise.h"
#include "filters.h"
#include "video.h"
#include "metal/utils.h"
#include "libavutil/avassert.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/mem.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/thread.h"

#include <assert.h>

extern const unsigned char ff_vf_dither_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_dither_videotoolbox_metallib_len;

/* libplacebo's enum pl_dither_method, as vf_libplacebo numbers it (-1 = none). */
enum {
    PL_DITHER_AUTO          = -2, /* from the preset */
    PL_DITHER_NONE          = -1,
    PL_DITHER_BLUE_NOISE    = 0,
    PL_DITHER_ORDERED_LUT   = 1,
    PL_DITHER_ORDERED_FIXED = 2,
    PL_DITHER_WHITE_NOISE   = 3,
};

/* libplacebo's render presets: pl_render_{fast,default,high_quality}_params. */
enum { PRESET_FAST, PRESET_DEFAULT, PRESET_HIGH_QUALITY };

enum { PLANES_AUTO = -1, PLANES_SEPARATE = 0, PLANES_JOINT = 1 };

enum DitherMethod {
    KERNEL_NONE = 0, KERNEL_BLUE_NOISE, KERNEL_ORDERED_LUT, KERNEL_ORDERED_FIXED, KERNEL_WHITE_NOISE,
};

/* Planar YUV without alpha has at most three planes. */
#define MAX_PLANES 3

/* Must match struct ditherParams in metal/vf_dither_videotoolbox.metal. */
struct mtlDitherParams {
    uint32_t in_shift;
    uint32_t out_shift;
    uint32_t out_max;
    uint32_t frame;
    uint32_t k;
    uint32_t r_shift;
    uint32_t b_shift;
    uint32_t up_shift;
    uint32_t in_depth;
    uint32_t in_max;
    uint32_t bias_bits;
    uint32_t lut_mask;
    uint32_t lut_xor[2];
    uint32_t lut_shift[2];
};

/* Everything that is not an Objective-C or Metal type. */
typedef struct DitherVTHead {
    const AVClass *class;

    /* options */
    int preset;
    int dithering;
    int lut_size;
    int temporal;
    enum AVPixelFormat out_format;
    int depth;
    int planes;

    /* resolved at configuration */
    enum DitherMethod method;
    int sizeb;
    int bias_bits;
    int do_temporal;
    int passthrough;
    int joint;
    int nb_planes;
    int two_channels[MAX_PLANES];
    const AVPixFmtDescriptor *in_desc, *out_desc;
    int in_depth, out_depth;
    int64_t frame_count;
    int warned_range;
    enum AVColorRange link_range; /* the frames context's, else the link's */

    AVBufferRef       *input_frames_ref;
    AVHWFramesContext *input_frames;
} DitherVTHead;

typedef struct API_AVAILABLE(macos(10.11), ios(8.3)) DitherVTContext {
    DitherVTHead h;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    // [0]: one-channel planes, or both planes with planes=joint; [1]: two-channel
    // planes. Limited range, then full range. Built in config_output.
    id<MTLComputePipelineState> pipeline[2][2];
    id<MTLBuffer> lutBuffer; // the matrix as uint16 ranks

    CVMetalTextureCacheRef textureCache;

    // The texture format of each plane of the input and the output, chosen in config_output.
    MTLPixelFormat src_format[MAX_PLANES];
    MTLPixelFormat dst_format[MAX_PLANES];
} DitherVTContext API_AVAILABLE(macos(10.11), ios(8.3));

// Using sizeof(DitherVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in dither_videotoolbox_init behind a check)
#define DITHER_VT_CTX_SIZE (sizeof(DitherVTHead) + sizeof(void*) * 9 + sizeof(NSUInteger) * 2 * MAX_PLANES)

/* Blue noise matrices are made once per process for each size, when a filter
 * first needs one: generating one takes about size^4 steps (on an M1 Max 3 ms
 * for 64x64, 70 ms for 128x128, 1.1 s for 256x256), and a player builds a
 * graph per session or channel. Sizes 2 to 8 one after another, 175 KB. */
#define BLUE_NOISE_OFFSET(sizeb) (((1 << (2 * (sizeb))) - 16) / 3)
static uint16_t blue_noise[BLUE_NOISE_OFFSET(FF_DITHER_MAX_SIZEB + 1)];
static uint8_t blue_noise_made[FF_DITHER_MAX_SIZEB + 1];
static AVMutex blue_noise_lock = AV_MUTEX_INITIALIZER;

static int get_blue_noise(uint16_t *out, int sizeb)
{
    uint16_t *m = blue_noise + BLUE_NOISE_OFFSET(sizeb);
    int ret = 0;

    av_assert0(sizeb >= 2 && sizeb <= FF_DITHER_MAX_SIZEB);
    ff_mutex_lock(&blue_noise_lock);
    if (!blue_noise_made[sizeb] && (ret = ff_dither_blue_noise(m, sizeb)) >= 0)
        blue_noise_made[sizeb] = 1;
    ff_mutex_unlock(&blue_noise_lock);
    if (ret >= 0)
        memcpy(out, m, sizeof(*m) << (2 * sizeb));
    return ret;
}

/* The layout the output keeps, with the next lower depth VideoToolbox maps. */
static enum AVPixelFormat default_output_format(enum AVPixelFormat in)
{
    switch (in) {
    case AV_PIX_FMT_P010: return AV_PIX_FMT_NV12;
    case AV_PIX_FMT_P210: return AV_PIX_FMT_NV16;
    case AV_PIX_FMT_P410: return AV_PIX_FMT_NV24;
    case AV_PIX_FMT_P216: return AV_PIX_FMT_P210;
    case AV_PIX_FMT_P416: return AV_PIX_FMT_P410;
    default:              return in;
    }
}

/* Planes as the kernel sees them: every component has the same depth and
 * shift, each plane has 1 or 2 channels of 1 or 2 bytes. */
static int check_layout(AVFilterContext *ctx, const AVPixFmtDescriptor *desc)
{
    if (!(desc->flags & AV_PIX_FMT_FLAG_PLANAR) || (desc->flags & AV_PIX_FMT_FLAG_ALPHA) ||
        (desc->flags & AV_PIX_FMT_FLAG_BE) || (desc->flags & AV_PIX_FMT_FLAG_RGB)) {
        av_log(ctx, AV_LOG_ERROR, "Pixel format %s is not supported\n", desc->name);
        return AVERROR(ENOSYS);
    }
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *c = &desc->comp[i];
        int pixel_size = (c->depth + c->shift + 7) / 8;
        if (c->depth != desc->comp[0].depth || c->shift != desc->comp[0].shift ||
            c->depth > 16 || pixel_size < 1 || pixel_size > 2 || c->step / pixel_size > 2) {
            av_log(ctx, AV_LOG_ERROR, "Pixel format %s is not supported\n", desc->name);
            return AVERROR(ENOSYS);
        }
    }
    return 0;
}

static int same_layout(const AVPixFmtDescriptor *a, const AVPixFmtDescriptor *b)
{
    if (a->nb_components != b->nb_components ||
        a->log2_chroma_w != b->log2_chroma_w || a->log2_chroma_h != b->log2_chroma_h)
        return 0;
    for (int i = 0; i < a->nb_components; i++) {
        int pa = (a->comp[i].depth + a->comp[i].shift + 7) / 8;
        int pb = (b->comp[i].depth + b->comp[i].shift + 7) / 8;
        if (a->comp[i].plane != b->comp[i].plane || a->comp[i].step / pa != b->comp[i].step / pb)
            return 0;
    }
    return 1;
}

/* Two planes: one channel of luma, then two channels of chroma. */
static int is_semi_planar(const AVPixFmtDescriptor *d)
{
    int ps = (d->comp[0].depth + d->comp[0].shift + 7) / 8;
    return d->nb_components == 3 && av_pix_fmt_count_planes(av_pix_fmt_desc_get_id(d)) == 2 &&
           d->comp[0].step / ps == 1 && d->comp[1].plane == 1 && d->comp[2].plane == 1;
}

/* The unsigned integer texture format of plane p of desc. */
static MTLPixelFormat plane_format(const AVPixFmtDescriptor *desc, int p) API_AVAILABLE(macos(10.11), ios(8.3))
{
    const int pixel_size = (desc->comp[0].depth + desc->comp[0].shift + 7) / 8;
    int channels = 1;

    for (int i = 0; i < desc->nb_components; i++) {
        if (desc->comp[i].plane == p) {
            channels = desc->comp[i].step / pixel_size;
            break;
        }
    }
    if (pixel_size == 1)
        return channels == 1 ? MTLPixelFormatR8Uint : MTLPixelFormatRG8Uint;
    return channels == 1 ? MTLPixelFormatR16Uint : MTLPixelFormatRG16Uint;
}

/*
 * libplacebo's temporal mode maps pos = fract((xy + 0.5) / size) through
 * fract(rot * pos + 1), rot the column-major matrix
 * {{cos r, -sin r}, {m sin r, m cos r}}, r = phase * pi / 2,
 * m = phase < 4 ? 1 : -1. On matrix indices (x, y wrapped to the matrix,
 * M = size - 1) that is one of the eight symmetries of the square:
 *
 *   phase  0       1         2             3         4         5             6         7
 *   entry  (x, y)  (y, M-x)  (M-x, M-y)    (M-y, x)  (x, M-y)  (M-y, M-x)    (M-x, y)  (y, x)
 *
 * Per phase: whether the axes swap, and whether the matrix x and y are
 * flipped (M - v is v ^ M).
 */
static const uint8_t temporal_symmetry[8][3] = {
    { 0, 0, 0 }, { 1, 0, 1 }, { 0, 1, 1 }, { 1, 1, 0 },
    { 0, 0, 1 }, { 1, 1, 1 }, { 0, 1, 0 }, { 1, 0, 0 },
};

/* The matrix size as log2: blue noise and ordered as configured, ordered_fixed
 * 16x16, none a 1x1 matrix holding 1/2. White noise reads no matrix. */
static int matrix_sizeb(const DitherVTHead *h)
{
    switch (h->method) {
    case KERNEL_BLUE_NOISE:
    case KERNEL_ORDERED_LUT:   return h->sizeb;
    case KERNEL_ORDERED_FIXED: return 4;
    default:                   return 0;
    }
}

/* Returns 1 for full range. */
static int make_params(DitherVTHead *h, const AVFrame *in, struct mtlDitherParams *par)
{
    const AVComponentDescriptor *ic = &h->in_desc->comp[0];
    const AVComponentDescriptor *oc = &h->out_desc->comp[0];
    const int sizeb = matrix_sizeb(h);
    const uint32_t mask = (1u << sizeb) - 1;
    const uint8_t *sym = temporal_symmetry[h->do_temporal ? h->frame_count % 8 : 0];
    const uint32_t xor_x = sym[1] ? mask : 0, xor_y = sym[2] ? mask : 0;
    const int k = h->in_depth - h->out_depth;
    const int m = FFMAX(h->bias_bits, k);
    /* The frame's range, else the one config_output settled on. Unspecified
     * is limited, as for every video codec. */
    enum AVColorRange range = in->color_range != AVCOL_RANGE_UNSPECIFIED ? in->color_range : h->link_range;

    *par = (struct mtlDitherParams) {
        .in_shift   = ic->shift,
        .out_shift  = oc->shift + oc->depth - h->out_depth,
        .out_max    = (1u << h->out_depth) - 1,
        .frame      = h->do_temporal ? (uint32_t)h->frame_count : 0,
        .k          = k,
        .r_shift    = m - k,
        .b_shift    = m - h->bias_bits,
        .up_shift   = m,
        .in_depth   = h->in_depth,
        .in_max     = (1u << h->in_depth) - 1,
        .bias_bits  = h->bias_bits,
        .lut_mask   = mask,
        /* the matrix x goes to the low bits of the index, the matrix y above it */
        .lut_xor    = { sym[0] ? xor_y : xor_x, sym[0] ? xor_x : xor_y },
        .lut_shift  = { sym[0] ? sizeb : 0,     sym[0] ? 0 : sizeb },
    };
    return range == AVCOL_RANGE_JPEG;
}

/*
 * Encodes the dither of src into dst on an encoder the caller owns. It does
 * not commit or wait, so a caller can put it in a command buffer with other
 * GPU stages. The textures it maps are returned in tex (*nb_tex of them) and
 * must stay alive until the GPU has finished.
 */
static int encode_dither(AVFilterContext *ctx, id<MTLComputeCommandEncoder> encoder,
                         CVPixelBufferRef src, CVPixelBufferRef dst,
                         const struct mtlDitherParams *par, int full_range,
                         CVMetalTextureRef *tex, int *nb_tex) API_AVAILABLE(macos(10.11), ios(8.3))
{
    DitherVTContext *s = ctx->priv;
    DitherVTHead *h = &s->h;

    *nb_tex = 0;
    [encoder setBuffer:s->lutBuffer offset:0 atIndex:0];
    [encoder setBytes:par length:sizeof(*par) atIndex:1];

    if (h->joint) {
        id<MTLTexture> dst_y;
        tex[0] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst, 0, s->dst_format[0]);
        tex[1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst, 1, s->dst_format[1]);
        tex[2] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, 0, s->src_format[0]);
        tex[3] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, 1, s->src_format[1]);
        *nb_tex = 4;
        for (int i = 0; i < 4; i++)
            if (!tex[i])
                return AVERROR_EXTERNAL; /* the helper has logged it */
        for (int i = 0; i < 4; i++)
            [encoder setTexture:CVMetalTextureGetTexture(tex[i]) atIndex:i];
        dst_y = CVMetalTextureGetTexture(tex[0]);
        ff_metal_compute_encoder_dispatch(s->mtlDevice, s->pipeline[0][full_range], encoder,
                                          dst_y.width, dst_y.height);
        return 0;
    }

    for (int p = 0; p < h->nb_planes; p++) {
        CVMetalTextureRef *t = &tex[*nb_tex];
        id<MTLTexture> dt;

        t[0] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst, p, s->dst_format[p]);
        t[1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, p, s->src_format[p]);
        *nb_tex += 2;
        if (!t[0] || !t[1])
            return AVERROR_EXTERNAL;
        dt = CVMetalTextureGetTexture(t[0]);
        [encoder setTexture:dt atIndex:0];
        [encoder setTexture:CVMetalTextureGetTexture(t[1]) atIndex:1];
        ff_metal_compute_encoder_dispatch(s->mtlDevice, s->pipeline[h->two_channels[p]][full_range],
                                          encoder, dt.width, dt.height);
    }
    return 0;
}

static int do_filter_frame(AVFilterLink *inlink, AVFrame *in) API_AVAILABLE(macos(10.11), ios(8.3))
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    DitherVTContext *s = ctx->priv;
    DitherVTHead *h = &s->h;
    // Two textures per plane, or four for the joint kernel.
    CVMetalTextureRef tex[2 * MAX_PLANES] = { NULL };
    struct mtlDitherParams par;
    int nb_tex = 0, ret = 0, full_range;
    AVFrame *out;

    if (h->passthrough)
        return ff_filter_frame(outlink, in);

    full_range = make_params(h, in, &par);
    if (full_range && h->out_depth < h->out_desc->comp[0].depth) {
        if (!h->warned_range)
            av_log(ctx, AV_LOG_ERROR, "A depth below the output format's needs limited range input\n");
        h->warned_range = 1;
        av_frame_free(&in);
        return AVERROR(EINVAL);
    }

    out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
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
            ret = encode_dither(ctx, encoder, (CVPixelBufferRef)in->data[3],
                                (CVPixelBufferRef)out->data[3], &par, full_range, tex, &nb_tex);
            [encoder endEncoding];
            if (ret >= 0) {
                [buffer commit];
                [buffer waitUntilCompleted];
                if (buffer.status == MTLCommandBufferStatusError) {
                    av_log(ctx, AV_LOG_ERROR, "Metal command buffer failed: %s\n",
                           buffer.error.localizedDescription.UTF8String);
                    ret = AVERROR_EXTERNAL;
                }
            }
        }
    }

    for (int i = 0; i < nb_tex; i++)
        if (tex[i])
            CFRelease(tex[i]);

    if (ret >= 0)
        ret = av_frame_copy_props(out, in);
    if (ret < 0) {
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
    }
    // The pool hands out the same pixel buffer again, and propagation only adds
    // keys, so an earlier frame's color tags would survive on an untagged one.
    CVBufferRemoveAllAttachments((CVPixelBufferRef)out->data[3]);
    CVBufferPropagateAttachments((CVPixelBufferRef)in->data[3], (CVPixelBufferRef)out->data[3]);
    h->frame_count++;
    av_frame_free(&in);
    return ff_filter_frame(outlink, out);
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    if (@available(macOS 10.11, iOS 8.3, *))
        return do_filter_frame(inlink, in);
    av_frame_free(&in);
    return AVERROR(ENOSYS);
}

static av_cold void do_uninit(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    DitherVTContext *s = ctx->priv;

    av_buffer_unref(&s->h.input_frames_ref);
    s->h.input_frames = NULL;

    ff_objc_release(&s->lutBuffer);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            ff_objc_release(&s->pipeline[i][j]);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}

static av_cold void dither_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.11, iOS 8.3, *)) {
        do_uninit(ctx);
    }
}

static id<MTLComputePipelineState> make_pipeline(AVFilterContext *ctx, NSString *name)
    API_AVAILABLE(macos(10.11), ios(8.3))
{
    DitherVTContext *s = ctx->priv;
    NSError *err = nil;
    id<MTLFunction> function = [s->mtlLibrary newFunctionWithName:name];
    id<MTLComputePipelineState> pipeline;

    if (!function) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal function %s\n", name.UTF8String);
        return nil;
    }
    pipeline = [s->mtlDevice newComputePipelineStateWithFunction:function error:&err];
    [function release];
    if (err || !pipeline) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal compute pipeline: %s\n",
               err ? err.description.UTF8String : "unknown error");
        [pipeline release];
        return nil;
    }
    return pipeline;
}

static av_cold int do_init(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    DitherVTContext *s = ctx->priv;
    NSError *err = nil;
    CVReturn ret;

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_dither_videotoolbox_metallib_data,
        ff_vf_dither_videotoolbox_metallib_len,
        nil,
        nil);
    s->mtlLibrary = [s->mtlDevice newLibraryWithData:libData error:&err];
    dispatch_release(libData);
    libData = nil;
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to load Metal library: %s\n", err.description.UTF8String);
        goto fail;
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
    dither_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int dither_videotoolbox_init(AVFilterContext *ctx)
{
    DitherVTHead *h = ctx->priv;

    /* libplacebo's presets: fast renders without dithering; default and
     * high_quality both use pl_dither_default_params (blue noise, 64x64,
     * static). Options set explicitly win over the preset. */
    if (h->dithering == PL_DITHER_AUTO)
        h->dithering = h->preset == PRESET_FAST ? PL_DITHER_NONE : PL_DITHER_BLUE_NOISE;
    if (!h->lut_size)
        h->lut_size = 6;

    switch (h->dithering) {
    case PL_DITHER_NONE:          h->method = KERNEL_NONE;          h->bias_bits = 1;  break;
    case PL_DITHER_BLUE_NOISE:    h->method = KERNEL_BLUE_NOISE;    break;
    case PL_DITHER_ORDERED_LUT:   h->method = KERNEL_ORDERED_LUT;   break;
    case PL_DITHER_ORDERED_FIXED: h->method = KERNEL_ORDERED_FIXED; h->bias_bits = 8;  break;
    case PL_DITHER_WHITE_NOISE:   h->method = KERNEL_WHITE_NOISE;   h->bias_bits = 24; break;
    }
    h->sizeb = h->lut_size;
    if (h->method == KERNEL_BLUE_NOISE || h->method == KERNEL_ORDERED_LUT)
        h->bias_bits = 2 * h->sizeb;
    if (h->method == KERNEL_BLUE_NOISE && h->sizeb < 2) {
        av_log(ctx, AV_LOG_ERROR, "Blue noise needs dither_lut_size 2 or more\n");
        return AVERROR(EINVAL);
    }
    if (h->method == KERNEL_BLUE_NOISE && h->sizeb > 6)
        av_log(ctx, AV_LOG_WARNING, "A blue noise matrix above 64x64 takes long to generate, once per process "
               "(on an M1 Max about 70 ms for 128x128 and 1.1 s for 256x256)\n");
    h->do_temporal = h->temporal && h->method != KERNEL_NONE;

    if (@available(macOS 10.11, iOS 8.3, *)) {
        // Ensure we calculated DITHER_VT_CTX_SIZE correctly
        static_assert(DITHER_VT_CTX_SIZE == sizeof(DitherVTContext), "Incorrect DITHER_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "dither_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int make_lut(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    DitherVTContext *s = ctx->priv;
    DitherVTHead *h = &s->h;
    const int n = 1 << (2 * matrix_sizeb(h));
    uint16_t *data;

    // MTLResourceCPUCacheModeDefaultCache is 0, the same options as
    // MTLResourceStorageModeShared, without that constant's iOS 9 requirement.
    // White noise binds a one-entry buffer it does not read.
    ff_objc_release(&s->lutBuffer);
    s->lutBuffer = [s->mtlDevice newBufferWithLength:n * sizeof(uint16_t)
                                             options:MTLResourceCPUCacheModeDefaultCache];
    if (!s->lutBuffer)
        return AVERROR(ENOMEM);
    data = s->lutBuffer.contents;

    switch (h->method) {
    case KERNEL_BLUE_NOISE:    return get_blue_noise(data, h->sizeb);
    case KERNEL_ORDERED_LUT:   ff_dither_bayer(data, h->sizeb); break;
    case KERNEL_ORDERED_FIXED: ff_dither_ordered_fixed(data);   break;
    default:                   data[0] = 1;                     break; /* 1/2 with bias_bits 1 */
    }
    return 0;
}

/* The kernels this configuration runs, for limited and full range. */
static int make_pipelines(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    // [plane1, plane2, joint][matrix, white noise][limited, full range]
    NSString *const names[3][2][2] = {
        { { @"dither_plane1_matrix", @"dither_plane1_matrix_full" },
          { @"dither_plane1_white",  @"dither_plane1_white_full"  } },
        { { @"dither_plane2_matrix", @"dither_plane2_matrix_full" },
          { @"dither_plane2_white",  @"dither_plane2_white_full"  } },
        { { @"dither_joint_matrix",  @"dither_joint_matrix_full"  },
          { @"dither_joint_white",   @"dither_joint_white_full"   } },
    };
    DitherVTContext *s = ctx->priv;
    DitherVTHead *h = &s->h;
    const int white = h->method == KERNEL_WHITE_NOISE;

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            ff_objc_release(&s->pipeline[i][j]);
            if (h->joint && i)
                continue;
            s->pipeline[i][j] = make_pipeline(ctx, names[h->joint ? 2 : i][white][j]);
            if (!s->pipeline[i][j])
                return AVERROR_EXTERNAL;
        }
    }
    return 0;
}

static int config_input(AVFilterLink *inlink)
{
    FilterLink *l = ff_filter_link(inlink);
    AVFilterContext *ctx = inlink->dst;
    DitherVTHead *h = ctx->priv;

    if (!l->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "A hardware frames reference is "
               "required to associate the processing device.\n");
        return AVERROR(EINVAL);
    }
    av_buffer_unref(&h->input_frames_ref);
    h->input_frames_ref = av_buffer_ref(l->hw_frames_ctx);
    if (!h->input_frames_ref) {
        av_log(ctx, AV_LOG_ERROR, "A input frames reference create "
               "failed.\n");
        return AVERROR(ENOMEM);
    }
    h->input_frames = (AVHWFramesContext *)h->input_frames_ref->data;
    return 0;
}

static int do_config_output(AVFilterLink *outlink) API_AVAILABLE(macos(10.11), ios(8.3))
{
    static const char *const method_names[] = { "none", "blue", "ordered", "ordered_fixed", "white" };
    AVFilterContext *ctx = outlink->src;
    FilterLink *outl = ff_filter_link(outlink);
    FilterLink *inl  = ff_filter_link(ctx->inputs[0]);
    DitherVTContext *s = ctx->priv;
    DitherVTHead *h = &s->h;
    enum AVPixelFormat in_fmt = h->input_frames->sw_format, out_fmt;
    AVHWFramesContext *out_frames;
    int ret;

    // Refuse what the kernel cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    h->in_desc = av_pix_fmt_desc_get(in_fmt);
    if ((ret = check_layout(ctx, h->in_desc)) < 0)
        return ret;
    out_fmt = h->out_format != AV_PIX_FMT_NONE ? h->out_format : default_output_format(in_fmt);
    h->out_desc = av_pix_fmt_desc_get(out_fmt);
    if (!h->out_desc || (ret = check_layout(ctx, h->out_desc)) < 0)
        return h->out_desc ? ret : AVERROR(EINVAL);
    if (!same_layout(h->in_desc, h->out_desc)) {
        av_log(ctx, AV_LOG_ERROR, "Output format %s does not have the planes of %s\n",
               h->out_desc->name, h->in_desc->name);
        return AVERROR(EINVAL);
    }
    h->nb_planes = av_pix_fmt_count_planes(in_fmt);
    av_assert0(h->nb_planes <= MAX_PLANES);
    for (int p = 0; p < h->nb_planes; p++) {
        s->src_format[p] = plane_format(h->in_desc, p);
        s->dst_format[p] = plane_format(h->out_desc, p);
        h->two_channels[p] = s->src_format[p] == MTLPixelFormatRG8Uint ||
                             s->src_format[p] == MTLPixelFormatRG16Uint;
    }

    // The output pool's pixel format (420v or 420f) and the scaled or shifted
    // grid follow the range, so fall back to the negotiated one when the input
    // frames context leaves it open.
    h->link_range = ((AVVTFramesContext *)h->input_frames->hwctx)->color_range;
    if (h->link_range == AVCOL_RANGE_UNSPECIFIED)
        h->link_range = ctx->inputs[0]->color_range;

    h->in_depth  = h->in_desc->comp[0].depth;
    h->out_depth = h->depth ? h->depth : h->out_desc->comp[0].depth;
    if (h->out_depth > h->out_desc->comp[0].depth || h->out_depth > h->in_depth) {
        av_log(ctx, AV_LOG_ERROR, "Dither only reduces depth: %d-bit %s to %d bits in %s\n",
               h->in_depth, h->in_desc->name, h->out_depth, h->out_desc->name);
        return AVERROR(EINVAL);
    }

    /* A frame whose own range says otherwise is still checked in filter_frame. */
    if (h->out_depth < h->out_desc->comp[0].depth && h->link_range == AVCOL_RANGE_JPEG) {
        av_log(ctx, AV_LOG_ERROR, "A depth below the output format's needs limited range input\n");
        return AVERROR(EINVAL);
    }

    /* auto is one plane per dispatch. Since the joint kernel works the bias
     * out once for both planes, it measures 7 to 18% faster on an M1 Max (it
     * was 3 to 8% slower); auto stays until Apple TV GPUs are measured. */
    h->joint = h->planes == PLANES_JOINT;
    if (h->joint && !is_semi_planar(h->in_desc)) {
        av_log(ctx, AV_LOG_ERROR, "planes=joint needs a two-plane format, not %s\n", h->in_desc->name);
        return AVERROR(EINVAL);
    }

    /* As libplacebo's renderer: nothing to do when no depth is lost. The
     * output link then takes the input's frames context, so the frames passed
     * on belong to the context it advertises. */
    h->passthrough = out_fmt == in_fmt && h->out_depth == h->in_depth;
    av_buffer_unref(&outl->hw_frames_ctx);
    if (h->passthrough) {
        av_log(ctx, AV_LOG_VERBOSE, "%s keeps its depth, frames pass through\n", h->in_desc->name);
        outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
        return outl->hw_frames_ctx ? 0 : AVERROR(ENOMEM);
    }

    if ((ret = make_lut(ctx)) < 0 || (ret = make_pipelines(ctx)) < 0)
        return ret;

    outl->hw_frames_ctx = av_hwframe_ctx_alloc(h->input_frames->device_ref);
    if (!outl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create HW frame context "
               "for output.\n");
        return AVERROR(ENOMEM);
    }
    out_frames = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_frames->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_frames->sw_format = out_fmt;
    out_frames->width     = ctx->inputs[0]->w;
    out_frames->height    = ctx->inputs[0]->h;
    ((AVVTFramesContext *)out_frames->hwctx)->color_range = h->link_range;

    ret = ff_filter_init_hw_frames(ctx, outlink, 10);
    if (ret < 0)
        return ret;
    ret = av_hwframe_ctx_init(outl->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to initialise VideoToolbox frame "
               "context for output: %d\n", ret);
        return ret;
    }

    outlink->w = ctx->inputs[0]->w;
    outlink->h = ctx->inputs[0]->h;
    av_log(ctx, AV_LOG_VERBOSE, "Dithering %s to %d bits in %s: %s%s, %s\n",
           h->in_desc->name, h->out_depth, h->out_desc->name, method_names[h->method],
           h->do_temporal ? " temporal" : "", h->joint ? "both planes per dispatch" : "one plane per dispatch");
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    if (@available(macOS 10.11, iOS 8.3, *)) {
        return do_config_output(outlink);
    } else {
        av_log(ctx, AV_LOG_ERROR, "dither_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

#define OFFSET(x) offsetof(DitherVTHead, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM

static const AVOption dither_videotoolbox_options[] = {
    { "preset", "libplacebo render preset the dither options default to", OFFSET(preset), AV_OPT_TYPE_INT, {.i64 = PRESET_DEFAULT}, 0, 2, FLAGS, .unit = "preset" },
        { "fast",         "no dithering (rounding)",            0, AV_OPT_TYPE_CONST, {.i64 = PRESET_FAST},         0, 0, FLAGS, .unit = "preset" },
        { "default",      "blue noise, 64x64, static",          0, AV_OPT_TYPE_CONST, {.i64 = PRESET_DEFAULT},      0, 0, FLAGS, .unit = "preset" },
        { "high_quality", "blue noise, 64x64, static",          0, AV_OPT_TYPE_CONST, {.i64 = PRESET_HIGH_QUALITY}, 0, 0, FLAGS, .unit = "preset" },
    /* vf_libplacebo's dither options: same names and values. auto and 0 take the
     * preset's value; unlike vf_libplacebo, none is a runtime command. */
    { "dithering", "Dither method to use", OFFSET(dithering), AV_OPT_TYPE_INT, {.i64 = PL_DITHER_AUTO}, PL_DITHER_AUTO, PL_DITHER_WHITE_NOISE, FLAGS, .unit = "dither" },
        { "auto",          "from the preset",         0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_AUTO},          0, 0, FLAGS, .unit = "dither" },
        { "none",          "Disable dithering",       0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_NONE},          0, 0, FLAGS, .unit = "dither" },
        { "blue",          "Blue noise",              0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_BLUE_NOISE},    0, 0, FLAGS, .unit = "dither" },
        { "ordered",       "Ordered LUT",             0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_ORDERED_LUT},   0, 0, FLAGS, .unit = "dither" },
        { "ordered_fixed", "Fixed function ordered",  0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_ORDERED_FIXED}, 0, 0, FLAGS, .unit = "dither" },
        { "white",         "White noise",             0, AV_OPT_TYPE_CONST, {.i64 = PL_DITHER_WHITE_NOISE},   0, 0, FLAGS, .unit = "dither" },
    { "dither_lut_size", "Dithering LUT size (log2), 0 for the preset's", OFFSET(lut_size), AV_OPT_TYPE_INT, {.i64 = 0}, 0, FF_DITHER_MAX_SIZEB, FLAGS },
    { "dither_temporal", "Enable temporal dithering", OFFSET(temporal), AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, FLAGS },
    /* Output. */
    { "format", "Output pixel format (default: the next lower depth of the input's layout)", OFFSET(out_format), AV_OPT_TYPE_PIXEL_FMT, {.i64 = AV_PIX_FMT_NONE}, -1, INT_MAX, FLAGS },
    { "depth",  "Target depth in bits, 0 for the output format's", OFFSET(depth), AV_OPT_TYPE_INT, {.i64 = 0}, 0, 16, FLAGS },
    { "planes", "Planes per GPU dispatch", OFFSET(planes), AV_OPT_TYPE_INT, {.i64 = PLANES_AUTO}, PLANES_AUTO, PLANES_JOINT, FLAGS, .unit = "planes" },
        { "auto",     "one plane per dispatch",       0, AV_OPT_TYPE_CONST, {.i64 = PLANES_AUTO},     0, 0, FLAGS, .unit = "planes" },
        { "separate", "one plane per dispatch",       0, AV_OPT_TYPE_CONST, {.i64 = PLANES_SEPARATE}, 0, 0, FLAGS, .unit = "planes" },
        { "joint",    "both planes in one dispatch",  0, AV_OPT_TYPE_CONST, {.i64 = PLANES_JOINT},    0, 0, FLAGS, .unit = "planes" },
    { NULL }
};

AVFILTER_DEFINE_CLASS(dither_videotoolbox);

static const AVFilterPad dither_videotoolbox_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
        .config_props = config_input,
    },
};

static const AVFilterPad dither_videotoolbox_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_dither_videotoolbox = {
    .p.name         = "dither_videotoolbox",
    .p.description  = NULL_IF_CONFIG_SMALL("Dither VideoToolbox frames to a lower bit depth using Metal compute"),
    .p.priv_class   = &dither_videotoolbox_class,
    .priv_size      = DITHER_VT_CTX_SIZE,
    .init           = dither_videotoolbox_init,
    .uninit         = dither_videotoolbox_uninit,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(dither_videotoolbox_inputs),
    FILTER_OUTPUTS(dither_videotoolbox_outputs),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

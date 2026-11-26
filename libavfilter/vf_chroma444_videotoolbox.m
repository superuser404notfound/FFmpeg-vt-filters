/*
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 * Copyright (c) 2026 Michael Connelly
 *
 * Chroma upsampling (4:2:0 to 4:4:4) for VideoToolbox frames using Metal
 * compute, with libplacebo's scalers.
 *
 * The scalers, their presets and the sampling are libplacebo's
 * (src/filters.c, src/shaders/sampling.c, src/renderer.c; by Niklas Haas and
 * the libplacebo contributors, LGPL-2.1-or-later; checked against libplacebo
 * 7.387.0), ported in chroma_weights.c and
 * metal/vf_chroma444_videotoolbox.metal. The Metal setup, the texture
 * handling and the one command buffer per frame follow
 * vf_bwdif_videotoolbox.m, which follows vf_yadif_videotoolbox.m.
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

#include "chroma_weights.h"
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

extern const unsigned char ff_vf_chroma444_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_chroma444_videotoolbox_metallib_len;

enum ChromaPreset {
    PRESET_FAST,         /* libplacebo pl_render_fast_params: built-in bilinear */
    PRESET_DEFAULT,      /* pl_render_default_params: lanczos */
    PRESET_HIGH_QUALITY, /* pl_render_high_quality_params: ewa_lanczossharp */
};

enum ChromaOutFormat {
    OUT_SAME,  /* same depth as the input: nv24 for 8-bit, p410 for 10-bit */
    OUT_NV24,
    OUT_P410,
    OUT_P416,
};

/* Two planes in, two out; or three in (yuv420p). */
#define NB_TEXTURES 5

/* Everything that is not an Objective-C or Metal type. */
typedef struct ChromaVTHead {
    const AVClass *class;

    /* options */
    int preset;
    char *filter_name;
    float antiring;
    int chroma_loc;
    int out_format;

    AVBufferRef *input_frames_ref;
    enum AVPixelFormat in_fmt, out_fmt;
    int filter;
    int planar;
    int in_depth, in_shift, in_bytes;
    int out_depth, out_shift, out_bytes;
    enum AVColorRange link_range; /* the frames context's, else the link's */

    /* weights for the siting last seen */
    int cur_loc;
    ChromaWeights weights;
    float packed[CHROMA_PACK_MAX];
    int npacked;

    /* GPU time, logged every TIMING_FRAMES frames at verbose level, so a
     * device run gives the cost the presets are chosen by. */
    double gpu_ms_sum, gpu_ms_max;
    int gpu_frames;
} ChromaVTHead;

typedef struct API_AVAILABLE(macos(10.12), ios(10.0)) ChromaVTContext {
    ChromaVTHead h;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    id<MTLComputePipelineState> mtlPipeline;

    CVMetalTextureCacheRef textureCache;

    // The texture format of each texture the kernel binds, chosen in config_output:
    // source luma, chroma (Cb, or CbCr), Cr (yuv420p only), destination luma, CbCr.
    MTLPixelFormat tex_format[NB_TEXTURES];
} ChromaVTContext API_AVAILABLE(macos(10.12), ios(10.0));

// Using sizeof(ChromaVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in chroma444_videotoolbox_init behind a check)
#define CHROMA_VT_CTX_SIZE (sizeof(ChromaVTHead) + sizeof(void*) * 5 + sizeof(NSUInteger) * NB_TEXTURES)

#define TIMING_FRAMES 300

static const char *const preset_filters[] = {
    [PRESET_FAST]         = "bilinear",
    [PRESET_DEFAULT]      = "lanczos",
    [PRESET_HIGH_QUALITY] = "ewa_lanczossharp",
};

/* The siting a frame is filtered with. libplacebo treats an unknown 4:2:0
 * location as left (MPEG-2, H.264, HEVC and VC-1's default). */
static enum AVChromaLocation effective_location(ChromaVTHead *h, const AVFrame *in)
{
    if (h->chroma_loc != AVCHROMA_LOC_UNSPECIFIED)
        return h->chroma_loc;
    if (in->chroma_location > AVCHROMA_LOC_UNSPECIFIED && in->chroma_location < AVCHROMA_LOC_NB)
        return in->chroma_location;
    return AVCHROMA_LOC_LEFT;
}

static int update_weights(AVFilterContext *ctx, enum AVChromaLocation loc)
{
    ChromaVTHead *h = ctx->priv;
    ChromaWeights w;
    int xpos, ypos, ret;

    if (loc == h->cur_loc)
        return 0;
    ret = av_chroma_location_enum_to_pos(&xpos, &ypos, loc);
    if (ret < 0)
        return ret;
    /* Computed aside, so a failure leaves the weights and the packed array
     * of the siting last seen as they were. */
    ret = ff_chroma_weights_init(&w, h->filter, xpos, ypos, 1, 1, h->antiring);
    if (ret < 0)
        return ret;
    /* The kernel loads one extra column and row for the later phase. */
    if (w.xstart[1] - w.xstart[0] < 0 || w.xstart[1] - w.xstart[0] > 1 ||
        w.ystart[1] - w.ystart[0] < 0 || w.ystart[1] - w.ystart[0] > 1)
        return AVERROR_BUG;
    h->weights = w;
    h->npacked = ff_chroma_weights_pack(&h->weights, h->packed);
    h->cur_loc = loc;
    av_log(ctx, AV_LOG_VERBOSE, "Chroma siting %s, filter %s, %d taps per axis%s\n",
           av_chroma_location_name(loc), ff_chroma_filter_info(h->filter)->name, h->weights.n,
           h->weights.antiring > 0 ? ", anti-ringing" : "");
    return 0;
}

static MTLPixelFormat plane_format(int bytes, int channels) API_AVAILABLE(macos(10.12), ios(10.0))
{
    if (bytes == 1)
        return channels == 1 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm;
    return channels == 1 ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm;
}

/*
 * Encode one frame into `buffer`. Kept apart from the commit so the same
 * encoding can join a shared command buffer once a host chains GPU stages
 * without a wait between them. The textures in `tex` must stay alive until
 * the buffer has completed.
 */
static int encode_frame(AVFilterContext *ctx, id<MTLCommandBuffer> buffer,
                        CVPixelBufferRef src, CVPixelBufferRef dst,
                        int width, int height, CVMetalTextureRef tex[NB_TEXTURES])
                        API_AVAILABLE(macos(10.12), ios(10.0))
{
    ChromaVTContext *s = ctx->priv;
    ChromaVTHead *h = &s->h;
    ChromaKernelParams kp;
    id<MTLComputeCommandEncoder> encoder;
    const int cw = AV_CEIL_RSHIFT(width, 1), ch = AV_CEIL_RSHIFT(height, 1);

    tex[0] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, 0, s->tex_format[0]);
    tex[1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, 1, s->tex_format[1]);
    if (h->planar)
        tex[2] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, src, 2, s->tex_format[2]);
    tex[3] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst, 0, s->tex_format[3]);
    tex[4] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst, 1, s->tex_format[4]);
    if (!tex[0] || !tex[1] || (h->planar && !tex[2]) || !tex[3] || !tex[4])
        return AVERROR_EXTERNAL; /* the helper has logged it */

    ff_chroma_kernel_params(&kp, &h->weights, cw, ch, width, height,
                            h->in_depth, h->in_shift, h->in_bytes,
                            h->out_depth, h->out_shift, h->out_bytes);

    encoder = buffer.computeCommandEncoder;
    if (!encoder) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal compute command encoder\n");
        return AVERROR_EXTERNAL;
    }
    [encoder setTexture:CVMetalTextureGetTexture(tex[0]) atIndex:0];
    [encoder setTexture:CVMetalTextureGetTexture(tex[1]) atIndex:1];
    if (h->planar)
        [encoder setTexture:CVMetalTextureGetTexture(tex[2]) atIndex:2];
    [encoder setTexture:CVMetalTextureGetTexture(tex[3]) atIndex:3];
    [encoder setTexture:CVMetalTextureGetTexture(tex[4]) atIndex:4];
    [encoder setBytes:&kp length:sizeof(kp) atIndex:0];
    [encoder setBytes:h->packed length:h->npacked * sizeof(float) atIndex:1];

    /* One thread per input chroma sample; each writes a 2x2 output block. The
     * helper uses non-uniform threadgroups only on GPUs that support them, and
     * the kernel skips threads past the chroma plane. */
    ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlPipeline, encoder, cw, ch);
    [encoder endEncoding];
    return 0;
}

static int do_filter_frame(AVFilterLink *link, AVFrame *in) API_AVAILABLE(macos(10.12), ios(10.0))
{
    AVFilterContext *ctx = link->dst;
    ChromaVTContext *s = ctx->priv;
    ChromaVTHead *h = &s->h;
    AVFilterLink *outlink = ctx->outputs[0];
    CVMetalTextureRef tex[NB_TEXTURES] = { NULL };
    CVPixelBufferRef dst_buf;
    AVFrame *out = NULL;
    int ret;

    ret = update_weights(ctx, effective_location(h, in));
    if (ret < 0)
        goto fail;

    out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;
    /* 4:4:4 has no chroma siting of its own. */
    out->chroma_location = AVCHROMA_LOC_UNSPECIFIED;
    dst_buf = (CVPixelBufferRef)out->data[3];

    // commandBuffer returns an autoreleased (+0) object and this file is built
    // without ARC, so the pool pop is its only release.
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = s->mtlQueue.commandBuffer;
        if (!buffer) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command buffer\n");
            ret = AVERROR_EXTERNAL;
        } else {
            ret = encode_frame(ctx, buffer, (CVPixelBufferRef)in->data[3], dst_buf,
                               in->width, in->height, tex);
            if (ret >= 0) {
                [buffer commit];
                [buffer waitUntilCompleted];
                if (buffer.status == MTLCommandBufferStatusError) {
                    av_log(ctx, AV_LOG_ERROR, "Metal command buffer failed: %s\n",
                           buffer.error.localizedDescription.UTF8String);
                    ret = AVERROR_EXTERNAL;
                } else if (@available(macOS 10.15, iOS 10.3, tvOS 10.2, *)) {
                    double ms = (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0;
                    h->gpu_ms_sum += ms;
                    h->gpu_ms_max = FFMAX(h->gpu_ms_max, ms);
                    if (++h->gpu_frames == TIMING_FRAMES) {
                        av_log(ctx, AV_LOG_VERBOSE, "timing: %s %dx%d %s, GPU %.3f ms mean, %.3f ms max over %d frames\n",
                               ff_chroma_filter_info(h->filter)->name, in->width, in->height,
                               av_get_pix_fmt_name(h->in_fmt), h->gpu_ms_sum / h->gpu_frames,
                               h->gpu_ms_max, h->gpu_frames);
                        h->gpu_ms_sum = h->gpu_ms_max = 0;
                        h->gpu_frames = 0;
                    }
                }
            }
        }
    }

    for (int i = 0; i < NB_TEXTURES; i++)
        if (tex[i])
            CFRelease(tex[i]);
    if (ret < 0)
        goto fail;

    // The pool hands out the same pixel buffer again, and propagation only adds
    // keys, so an earlier frame's color tags would survive on an untagged one.
    CVBufferRemoveAllAttachments(dst_buf);
    CVBufferPropagateAttachments((CVPixelBufferRef)in->data[3], dst_buf);
    // The output is 4:4:4: the input's chroma siting and subsampling no longer apply.
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferChromaLocationTopFieldKey);
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferChromaLocationBottomFieldKey);
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferChromaSubsamplingKey);

    av_frame_free(&in);
    return ff_filter_frame(outlink, out);

fail:
    av_frame_free(&in);
    av_frame_free(&out);
    return ret;
}

static int filter_frame(AVFilterLink *link, AVFrame *in)
{
    if (@available(macOS 10.12, iOS 10.0, *))
        return do_filter_frame(link, in);
    av_frame_free(&in);
    return AVERROR(ENOSYS);
}

static av_cold void do_uninit(AVFilterContext *ctx) API_AVAILABLE(macos(10.12), ios(10.0))
{
    ChromaVTContext *s = ctx->priv;

    av_buffer_unref(&s->h.input_frames_ref);

    ff_objc_release(&s->mtlPipeline);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}

static av_cold void chroma444_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        do_uninit(ctx);
    }
}

static av_cold int do_init(AVFilterContext *ctx) API_AVAILABLE(macos(10.12), ios(10.0))
{
    ChromaVTContext *s = ctx->priv;
    ChromaVTHead *h = &s->h;
    NSError *err = nil;
    CVReturn ret;
    const char *name = h->filter_name && *h->filter_name ? h->filter_name : preset_filters[h->preset];

    h->filter = ff_chroma_filter_from_name(name);
    if (h->filter < 0) {
        av_log(ctx, AV_LOG_ERROR, "Unknown filter '%s'\n", name);
        return AVERROR(EINVAL);
    }
    h->cur_loc = -1;

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_chroma444_videotoolbox_metallib_data,
        ff_vf_chroma444_videotoolbox_metallib_len,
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
    chroma444_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int chroma444_videotoolbox_init(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        // Ensure we calculated CHROMA_VT_CTX_SIZE correctly
        static_assert(CHROMA_VT_CTX_SIZE == sizeof(ChromaVTContext), "Incorrect CHROMA_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "chroma444_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

/* The pipeline is specialised per filter shape and input layout, not per
 * siting, so it is built once here. */
static int build_pipeline(AVFilterContext *ctx) API_AVAILABLE(macos(10.12), ios(10.0))
{
    ChromaVTContext *s = ctx->priv;
    ChromaVTHead *h = &s->h;
    ChromaWeights probe;
    NSError *err = nil;
    MTLFunctionConstantValues *fc;
    id<MTLFunction> fn;
    bool polar, planar, ring;
    int ntaps, ret;

    ret = ff_chroma_weights_init(&probe, h->filter, 0, 128, 1, 1, h->antiring);
    if (ret < 0)
        return ret;
    polar  = probe.polar;
    ntaps  = probe.n;
    planar = h->planar;
    ring   = probe.antiring > 0;

    fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&polar  type:MTLDataTypeBool atIndex:0];
    [fc setConstantValue:&ntaps  type:MTLDataTypeInt  atIndex:1];
    [fc setConstantValue:&planar type:MTLDataTypeBool atIndex:2];
    [fc setConstantValue:&ring   type:MTLDataTypeBool atIndex:3];
    fn = [s->mtlLibrary newFunctionWithName:@"chroma_upsample" constantValues:fc error:&err];
    [fc release];
    if (!fn) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal function: %s\n",
               err ? err.description.UTF8String : "unknown error");
        return AVERROR_EXTERNAL;
    }
    ff_objc_release(&s->mtlPipeline);
    s->mtlPipeline = [s->mtlDevice newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!s->mtlPipeline) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal compute pipeline: %s\n",
               err ? err.description.UTF8String : "unknown error");
        return AVERROR_EXTERNAL;
    }
    return 0;
}

static int config_input(AVFilterLink *inlink)
{
    FilterLink *l = ff_filter_link(inlink);
    AVFilterContext *ctx = inlink->dst;
    ChromaVTHead *h = ctx->priv;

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

    return 0;
}

static int do_config_output(AVFilterLink *outlink) API_AVAILABLE(macos(10.12), ios(10.0))
{
    AVFilterContext *ctx = outlink->src;
    ChromaVTContext *s = ctx->priv;
    ChromaVTHead *h = &s->h;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *outl = ff_filter_link(outlink);
    AVHWFramesContext *in_frames, *out_frames;
    const AVPixFmtDescriptor *idesc, *odesc;
    int ret;

    av_assert0(h->input_frames_ref);
    in_frames = (AVHWFramesContext *)h->input_frames_ref->data;

    // Refuse what the kernel cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    h->in_fmt = in_frames->sw_format;
    switch (h->in_fmt) {
    case AV_PIX_FMT_NV12:    h->planar = 0; break;
    case AV_PIX_FMT_P010:    h->planar = 0; break;
    case AV_PIX_FMT_YUV420P: h->planar = 1; break;
    default:
        av_log(ctx, AV_LOG_ERROR, "Pixel format %s is not supported; the input must be nv12, p010 or yuv420p\n",
               av_get_pix_fmt_name(h->in_fmt));
        return AVERROR(ENOSYS);
    }
    idesc = av_pix_fmt_desc_get(h->in_fmt);
    h->in_depth = idesc->comp[1].depth;
    h->in_shift = idesc->comp[1].shift;
    h->in_bytes = (idesc->comp[1].depth + idesc->comp[1].shift + 7) / 8;

    switch (h->out_format) {
    case OUT_NV24: h->out_fmt = AV_PIX_FMT_NV24; break;
    case OUT_P410: h->out_fmt = AV_PIX_FMT_P410; break;
    case OUT_P416: h->out_fmt = AV_PIX_FMT_P416; break;
    default:       h->out_fmt = h->in_depth > 8 ? AV_PIX_FMT_P410 : AV_PIX_FMT_NV24; break;
    }
    odesc = av_pix_fmt_desc_get(h->out_fmt);
    h->out_depth = odesc->comp[1].depth;
    h->out_shift = odesc->comp[1].shift;
    h->out_bytes = (odesc->comp[1].depth + odesc->comp[1].shift + 7) / 8;
    /* Reducing the depth would need dither, which is a separate, later stage. */
    if (h->out_depth < h->in_depth) {
        av_log(ctx, AV_LOG_ERROR, "Output %s is shallower than input %s; reducing depth is not supported\n",
               odesc->name, idesc->name);
        return AVERROR(EINVAL);
    }

    // The output pool's pixel format (444v or 444f) follows the range, so fall
    // back to the negotiated one when the input frames context leaves it open.
    h->link_range = ((AVVTFramesContext *)in_frames->hwctx)->color_range;
    if (h->link_range == AVCOL_RANGE_UNSPECIFIED)
        h->link_range = inlink->color_range;

    // CoreVideo has no full-range 16-bit 4:4:4 format, so the pool would fail
    // on the first frame.
    if (!av_map_videotoolbox_format_from_pixfmt2(h->out_fmt, h->link_range == AVCOL_RANGE_JPEG)) {
        av_log(ctx, AV_LOG_ERROR, "Output %s has no full range CoreVideo format\n", odesc->name);
        return AVERROR(EINVAL);
    }

    s->tex_format[0] = plane_format(h->in_bytes, 1);
    s->tex_format[1] = plane_format(h->in_bytes, h->planar ? 1 : 2);
    s->tex_format[2] = plane_format(h->in_bytes, 1);
    s->tex_format[3] = plane_format(h->out_bytes, 1);
    s->tex_format[4] = plane_format(h->out_bytes, 2);

    ret = build_pipeline(ctx);
    if (ret < 0)
        return ret;

    outlink->w = inlink->w;
    outlink->h = inlink->h;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!outl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create HW frame context "
               "for output.\n");
        return AVERROR(ENOMEM);
    }
    out_frames = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_frames->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_frames->sw_format = h->out_fmt;
    out_frames->width     = outlink->w;
    out_frames->height    = outlink->h;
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

    av_log(ctx, AV_LOG_VERBOSE, "%s -> %s, filter %s\n", idesc->name, odesc->name,
           ff_chroma_filter_info(h->filter)->name);
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    if (@available(macOS 10.12, iOS 10.0, *)) {
        return do_config_output(outlink);
    } else {
        av_log(ctx, AV_LOG_ERROR, "chroma444_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

#define OFFSET(x) offsetof(ChromaVTHead, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption chroma444_videotoolbox_options[] = {
    { "preset", "libplacebo preset whose chroma scaler to use", OFFSET(preset), AV_OPT_TYPE_INT,
        { .i64 = PRESET_DEFAULT }, 0, PRESET_HIGH_QUALITY, FLAGS, .unit = "preset" },
        { "fast",         "bilinear",         0, AV_OPT_TYPE_CONST, { .i64 = PRESET_FAST },         0, 0, FLAGS, .unit = "preset" },
        { "default",      "lanczos",          0, AV_OPT_TYPE_CONST, { .i64 = PRESET_DEFAULT },      0, 0, FLAGS, .unit = "preset" },
        { "high_quality", "ewa_lanczossharp", 0, AV_OPT_TYPE_CONST, { .i64 = PRESET_HIGH_QUALITY }, 0, 0, FLAGS, .unit = "preset" },
    { "filter", "scaler by libplacebo name (nearest, bilinear, hermite, catmull_rom, mitchell, spline16, "
                "spline36, spline64, lanczos, ewa_lanczos, ewa_lanczossharp, ewa_lanczos4sharpest); overrides preset",
        OFFSET(filter_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "antiring", "anti-ringing strength, 0 to 1 (a filter's own strength takes precedence, as in libplacebo)",
        OFFSET(antiring), AV_OPT_TYPE_FLOAT, { .dbl = 0.0 }, 0.0, 1.0, FLAGS },
    { "chroma_loc", "chroma siting; auto takes the frame's, and left when the frame has none",
        OFFSET(chroma_loc), AV_OPT_TYPE_INT, { .i64 = AVCHROMA_LOC_UNSPECIFIED },
        AVCHROMA_LOC_UNSPECIFIED, AVCHROMA_LOC_BOTTOM, FLAGS, .unit = "loc" },
        { "auto",       NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_UNSPECIFIED }, 0, 0, FLAGS, .unit = "loc" },
        { "left",       NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_LEFT },        0, 0, FLAGS, .unit = "loc" },
        { "center",     NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_CENTER },      0, 0, FLAGS, .unit = "loc" },
        { "topleft",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_TOPLEFT },     0, 0, FLAGS, .unit = "loc" },
        { "top",        NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_TOP },         0, 0, FLAGS, .unit = "loc" },
        { "bottomleft", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_BOTTOMLEFT },  0, 0, FLAGS, .unit = "loc" },
        { "bottom",     NULL, 0, AV_OPT_TYPE_CONST, { .i64 = AVCHROMA_LOC_BOTTOM },      0, 0, FLAGS, .unit = "loc" },
    { "format", "output format", OFFSET(out_format), AV_OPT_TYPE_INT, { .i64 = OUT_SAME }, OUT_SAME, OUT_P416, FLAGS, .unit = "format" },
        { "same", "nv24 for 8-bit input, p410 for 10-bit", 0, AV_OPT_TYPE_CONST, { .i64 = OUT_SAME }, 0, 0, FLAGS, .unit = "format" },
        { "nv24", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = OUT_NV24 }, 0, 0, FLAGS, .unit = "format" },
        { "p410", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = OUT_P410 }, 0, 0, FLAGS, .unit = "format" },
        { "p416", "16 bits, to keep precision for a later dither stage", 0, AV_OPT_TYPE_CONST, { .i64 = OUT_P416 }, 0, 0, FLAGS, .unit = "format" },
    { NULL },
};

AVFILTER_DEFINE_CLASS(chroma444_videotoolbox);

static const AVFilterPad chroma444_videotoolbox_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
        .config_props = config_input,
    },
};

static const AVFilterPad chroma444_videotoolbox_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_chroma444_videotoolbox = {
    .p.name         = "chroma444_videotoolbox",
    .p.description  = NULL_IF_CONFIG_SMALL("Upsample 4:2:0 chroma to 4:4:4 with libplacebo's scalers, for VideoToolbox frames using Metal compute"),
    .p.priv_class   = &chroma444_videotoolbox_class,
    .priv_size      = CHROMA_VT_CTX_SIZE,
    .init           = chroma444_videotoolbox_init,
    .uninit         = chroma444_videotoolbox_uninit,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(chroma444_videotoolbox_inputs),
    FILTER_OUTPUTS(chroma444_videotoolbox_outputs),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

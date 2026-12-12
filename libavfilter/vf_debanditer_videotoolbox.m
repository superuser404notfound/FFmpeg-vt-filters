/*
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 * Copyright (c) 2026 Michael Connelly
 *
 * Debanding for VideoToolbox frames using Metal compute.
 *
 * A port of libplacebo's pl_shader_deband() (src/shaders/sampling.c, by Niklas
 * Haas and the libplacebo contributors, LGPL-2.1-or-later, read at libplacebo
 * commit cb1ad12c), including its presets and its grain, to a libavfilter
 * filter on VideoToolbox frames. It is not a GPU version of vf_deband: the
 * algorithm differs (several iterations with a growing radius, a sampling
 * pattern that changes every frame), and so does the output. The filter
 * plumbing follows vf_bwdif_videotoolbox.m, which follows
 * vf_yadif_videotoolbox.m.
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
#include "libavutil/mastering_display_metadata.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include <assert.h>

extern const unsigned char ff_vf_debanditer_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_debanditer_videotoolbox_metallib_len;

/* libplacebo's render presets (pl_render_fast_params, pl_render_default_params,
 * pl_render_high_quality_params). Only their deband settings apply here: the
 * first two leave debanding off, high_quality uses pl_deband_default_params. */
enum DebandPreset {
    PRESET_DEFAULT,
    PRESET_FAST,
    PRESET_HIGH_QUALITY,
};

/* PL_DEBAND_DEFAULTS, libplacebo cb1ad12c. */
#define PL_ITERATIONS 1
#define PL_THRESHOLD  3.0f
#define PL_RADIUS     16.0f
#define PL_GRAIN      4.0f

/* PL_COLOR_SDR_WHITE and PL_COLOR_HLG_PEAK, in nits. */
#define SDR_WHITE 203.0f
#define HLG_PEAK  1000.0f

#define MAX_PLANES 4

/* A plane as the kernel sees it: its first component and its texel layout. */
typedef struct PlaneLayout {
    const AVComponentDescriptor *comp;
    int pixel_size;
    int channels;
    int chroma;
    int w, h;
} PlaneLayout;

typedef struct DebandVTHead {
    const AVClass *class;

    /* Options. -1 means "from the preset". */
    int   preset;
    int   iterations;
    float threshold;
    float radius;
    float grain;
    int   temporal;
    int   fuse;
    enum AVPixelFormat out_fmt;

    /* Resolved at init. */
    int   r_iterations;
    float r_threshold;
    float r_radius;
    float r_grain;

    AVBufferRef *device_ref;
    AVBufferRef *input_frames_ref;
    const AVPixFmtDescriptor *in_desc;
    const AVPixFmtDescriptor *out_desc;
    int full_range;
    int passthrough;
    int fused;
    int nb_planes;
    uint32_t frame_index;

    /* The planes of the input and the output, set in config_output. */
    PlaneLayout pin[MAX_PLANES], pout[MAX_PLANES];
} DebandVTHead;

typedef struct API_AVAILABLE(macos(10.12), ios(10.0)) DebandVTContext {
    DebandVTHead h;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    // Per plane: one-channel and two-channel planes; both planes at once.
    id<MTLComputePipelineState> mtlPipelineR;
    id<MTLComputePipelineState> mtlPipelineRG;
    id<MTLComputePipelineState> mtlPipelineFused;

    CVMetalTextureCacheRef textureCache;

    // The texture format of each plane of the input and the output, chosen in config_output.
    MTLPixelFormat src_format[MAX_PLANES];
    MTLPixelFormat dst_format[MAX_PLANES];
} DebandVTContext API_AVAILABLE(macos(10.12), ios(10.0));

// Using sizeof(DebandVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in debanditer_videotoolbox_init behind a check)
#define DEBAND_VT_CTX_SIZE (sizeof(DebandVTHead) + sizeof(void*) * 7 + sizeof(NSUInteger) * 2 * MAX_PLANES)

// Must match struct debandParams in metal/vf_debanditer_videotoolbox.metal.
struct mtlDebandParams {
    uint32_t width;
    uint32_t height;
    uint32_t out_shift;
    float    out_mul;
    float    out_max;
    float    threshold;
    float    radius;
    float    grain;
    float    neutral[2];
    uint32_t sub_x;
    uint32_t sub_y;
    uint32_t frame;
    uint32_t pad1;
};

static int plane_layout(const AVPixFmtDescriptor *desc, int plane, int w, int h,
                        PlaneLayout *pl)
{
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *comp = &desc->comp[i];
        if (comp->plane != plane)
            continue;
        pl->comp       = comp;
        pl->pixel_size = (comp->depth + comp->shift + 7) / 8;
        pl->channels   = comp->step / pl->pixel_size;
        pl->chroma     = i == 1 || i == 2;
        pl->w = pl->chroma ? AV_CEIL_RSHIFT(w, desc->log2_chroma_w) : w;
        pl->h = pl->chroma ? AV_CEIL_RSHIFT(h, desc->log2_chroma_h) : h;
        return 0;
    }
    return AVERROR(EINVAL);
}

/* Integer textures: the kernel reads and writes container values as they are. */
static MTLPixelFormat plane_format(const PlaneLayout *pl) API_AVAILABLE(macos(10.12), ios(10.0))
{
    if (pl->pixel_size == 1)
        return pl->channels == 1 ? MTLPixelFormatR8Uint : MTLPixelFormatRG8Uint;
    return pl->channels == 1 ? MTLPixelFormatR16Uint : MTLPixelFormatRG16Uint;
}

/* What the kernel can read and write: planar, at most two samples per texel,
 * samples of up to 16 bits in 8- or 16-bit containers, no alpha. */
static int check_format(AVFilterContext *ctx, const AVPixFmtDescriptor *desc, const char *what)
{
    if (!desc || !(desc->flags & AV_PIX_FMT_FLAG_PLANAR) ||
        (desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA | AV_PIX_FMT_FLAG_HWACCEL |
                        AV_PIX_FMT_FLAG_BITSTREAM)) ||
        desc->nb_components != 3) {
        av_log(ctx, AV_LOG_ERROR, "%s format %s is not planar YUV, which is not supported\n",
               what, desc ? desc->name : "unknown");
        return AVERROR(ENOSYS);
    }
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *comp = &desc->comp[i];
        int pixel_size = (comp->depth + comp->shift + 7) / 8;
        if (comp->depth > 16 || pixel_size < 1 || pixel_size > 2 ||
            (comp->shift && comp->depth + comp->shift != pixel_size * 8) ||
            comp->step / pixel_size > 2 || comp->depth != desc->comp[0].depth) {
            av_log(ctx, AV_LOG_ERROR, "%s format %s is not supported\n", what, desc->name);
            return AVERROR(ENOSYS);
        }
    }
    return 0;
}

static void plane_params(DebandVTHead *s, const PlaneLayout *in, const PlaneLayout *out,
                         float grain, struct mtlDebandParams *p)
{
    const int b  = in->comp->depth;
    const int t  = in->pixel_size * 8;
    const int bo = out->comp->depth;
    /* libplacebo works on normalized samples: pl_color_repr_normalize() on a
     * hardware frame, whose sample depth is the container's. One input code
     * is k of those units. */
    const double k = s->full_range ? 1.0 / ((1 << b) - 1)
                                   : (double)(1 << (t - b)) / ((1LL << t) - 1);

    memset(p, 0, sizeof(*p));
    p->width      = in->w;
    p->height     = in->h;
    p->out_shift  = out->comp->shift;
    p->out_mul    = s->full_range ? (float)(((1 << bo) - 1) / (double)((1 << b) - 1))
                                  : (bo >= b ? (float)(1 << (bo - b)) : 1.0f / (1 << (b - bo)));
    p->out_max    = (1 << bo) - 1;
    p->threshold  = (float)(s->r_threshold / 1000.0 / k);
    p->radius     = s->r_radius;
    p->grain      = (float)(grain / 1000.0 / k);
    /* The renderer's grain_neutral: black for luma, mid grey for chroma. */
    for (int c = 0; c < 2; c++)
        p->neutral[c] = in->chroma ? (float)(1 << (b - 1))
                                   : (s->full_range ? 0.0f : (float)(16 << (b - 8)));
    p->sub_x      = 1 << s->in_desc->log2_chroma_w;
    p->sub_y      = 1 << s->in_desc->log2_chroma_h;
    p->frame      = s->temporal ? s->frame_index : 0;
}

/* As plane_deband() in libplacebo's renderer.c: for HDR the grain is divided
 * by the source's peak relative to SDR white. The peak follows
 * pl_color_space_infer() closely enough for this purpose: the mastering
 * display peak, else MaxCLL, else 10000 nits for PQ and 1000 for HLG. */
static float frame_grain(DebandVTHead *s, const AVFrame *in)
{
    float peak = 0.0f;
    const AVFrameSideData *sd;

    if (in->color_trc != AVCOL_TRC_SMPTE2084 && in->color_trc != AVCOL_TRC_ARIB_STD_B67)
        return s->r_grain;

    if (in->color_trc == AVCOL_TRC_ARIB_STD_B67) {
        peak = HLG_PEAK;
    } else {
        if ((sd = av_frame_get_side_data(in, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA))) {
            const AVMasteringDisplayMetadata *m = (const AVMasteringDisplayMetadata *)sd->data;
            if (m->has_luminance)
                peak = av_q2d(m->max_luminance);
        }
        if (!peak && (sd = av_frame_get_side_data(in, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)))
            peak = ((const AVContentLightMetadata *)sd->data)->MaxCLL;
        if (!peak)
            peak = 10000.0f;
    }
    return s->r_grain / (peak / SDR_WHITE);
}

/*
 * Encodes the deband of one frame into encoder. This is the whole of the GPU
 * work, kept apart from the submission so that a caller which chains several
 * Metal filters into one command buffer can call it with its own encoder.
 * textures[2 * plane] is the destination, textures[2 * plane + 1] the source.
 */
static void encode_frame(AVFilterContext *ctx, id<MTLComputeCommandEncoder> encoder,
                         id<MTLTexture> textures[2 * MAX_PLANES],
                         const struct mtlDebandParams params[MAX_PLANES])
                         API_AVAILABLE(macos(10.12), ios(10.0))
{
    DebandVTContext *s = ctx->priv;

    if (s->h.fused) {
        [encoder setTexture:textures[0] atIndex:0];
        [encoder setTexture:textures[1] atIndex:1];
        [encoder setTexture:textures[2] atIndex:2];
        [encoder setTexture:textures[3] atIndex:3];
        [encoder setBytes:&params[0] length:sizeof(params[0]) atIndex:0];
        [encoder setBytes:&params[1] length:sizeof(params[1]) atIndex:1];
        ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlPipelineFused, encoder,
                                          params[1].width, params[1].height);
        return;
    }

    for (int i = 0; i < s->h.nb_planes; i++) {
        id<MTLComputePipelineState> pipeline = s->h.pin[i].channels == 1 ? s->mtlPipelineR
                                                                           : s->mtlPipelineRG;
        [encoder setTexture:textures[2 * i]     atIndex:0];
        [encoder setTexture:textures[2 * i + 1] atIndex:1];
        [encoder setBytes:&params[i] length:sizeof(params[i]) atIndex:0];
        ff_metal_compute_encoder_dispatch(s->mtlDevice, pipeline, encoder,
                                          params[i].width, params[i].height);
    }
}

static int do_filter_frame(AVFilterLink *inlink, AVFrame *in) API_AVAILABLE(macos(10.12), ios(10.0))
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    CVMetalTextureRef cvtex[2 * MAX_PLANES] = { NULL };
    id<MTLTexture> textures[2 * MAX_PLANES] = { nil };
    struct mtlDebandParams params[MAX_PLANES];
    AVFrame *out = NULL;
    float grain;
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

    grain = frame_grain(h, in);
    for (int i = 0; i < h->nb_planes; i++) {
        plane_params(h, &h->pin[i], &h->pout[i], grain, &params[i]);

        cvtex[2 * i]     = ff_metal_texture_from_pixbuf(ctx, s->textureCache,
                                                        (CVPixelBufferRef)out->data[3], i,
                                                        s->dst_format[i]);
        cvtex[2 * i + 1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache,
                                                        (CVPixelBufferRef)in->data[3], i,
                                                        s->src_format[i]);
        // The helper has logged the failure.
        if (!cvtex[2 * i] || !cvtex[2 * i + 1]) {
            ret = AVERROR_EXTERNAL;
            goto fail;
        }
        textures[2 * i]     = CVMetalTextureGetTexture(cvtex[2 * i]);
        textures[2 * i + 1] = CVMetalTextureGetTexture(cvtex[2 * i + 1]);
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
            encode_frame(ctx, encoder, textures, params);
            [encoder endEncoding];
            [buffer commit];
            [buffer waitUntilCompleted];
            if (buffer.status == MTLCommandBufferStatusError) {
                av_log(ctx, AV_LOG_ERROR, "Metal command buffer failed: %s\n",
                       buffer.error.localizedDescription.UTF8String);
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
    h->frame_index++;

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
    DebandVTContext *s = ctx->priv;

    av_buffer_unref(&s->h.device_ref);
    av_buffer_unref(&s->h.input_frames_ref);

    ff_objc_release(&s->mtlPipelineFused);
    ff_objc_release(&s->mtlPipelineRG);
    ff_objc_release(&s->mtlPipelineR);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}

static av_cold void debanditer_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        do_uninit(ctx);
    }
}

static id<MTLComputePipelineState> make_pipeline(AVFilterContext *ctx, NSString *name)
    API_AVAILABLE(macos(10.12), ios(10.0))
{
    DebandVTContext *s = ctx->priv;
    MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLFunction> function;
    NSError *err = nil;
    int iterations = s->h.r_iterations;
    bool grain = s->h.r_grain > 0.0f;
    uint32_t shift = s->h.in_desc->comp[0].shift;

    [values setConstantValue:&iterations type:MTLDataTypeInt  atIndex:0];
    [values setConstantValue:&grain      type:MTLDataTypeBool atIndex:1];
    [values setConstantValue:&shift      type:MTLDataTypeUInt atIndex:2];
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
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    NSError *err = nil;
    CVReturn ret;

    // -1 is the "from the preset" value; other negative values are refused, as
    // libplacebo refuses them.
    if ((h->threshold < 0 && h->threshold != -1) ||
        (h->radius    < 0 && h->radius    != -1) ||
        (h->grain     < 0 && h->grain     != -1)) {
        av_log(ctx, AV_LOG_ERROR, "threshold, radius and grain must be 0 or more, "
               "or -1 for the preset's value\n");
        return AVERROR(EINVAL);
    }

    switch (h->preset) {
    case PRESET_FAST:
    case PRESET_DEFAULT:
        // libplacebo leaves deband_params unset in both: no debanding.
        h->r_iterations = 0;
        h->r_threshold  = PL_THRESHOLD;
        h->r_radius     = PL_RADIUS;
        h->r_grain      = 0.0f;
        break;
    case PRESET_HIGH_QUALITY:
        h->r_iterations = PL_ITERATIONS;
        h->r_threshold  = PL_THRESHOLD;
        h->r_radius     = PL_RADIUS;
        h->r_grain      = PL_GRAIN;
        break;
    }
    if (h->iterations >= 0) h->r_iterations = h->iterations;
    if (h->threshold  >= 0) h->r_threshold  = h->threshold;
    if (h->radius     >= 0) h->r_radius     = h->radius;
    if (h->grain      >= 0) h->r_grain      = h->grain;

    av_log(ctx, AV_LOG_VERBOSE, "iterations=%d threshold=%g radius=%g grain=%g temporal=%d\n",
           h->r_iterations, h->r_threshold, h->r_radius, h->r_grain, h->temporal);

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_debanditer_videotoolbox_metallib_data,
        ff_vf_debanditer_videotoolbox_metallib_len,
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
    debanditer_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int debanditer_videotoolbox_init(AVFilterContext *ctx)
{
    if (@available(macOS 10.12, iOS 10.0, *)) {
        // Ensure we calculated DEBAND_VT_CTX_SIZE correctly
        static_assert(DEBAND_VT_CTX_SIZE == sizeof(DebandVTContext), "Incorrect DEBAND_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "debanditer_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int config_input(AVFilterLink *inlink)
{
    FilterLink *l = ff_filter_link(inlink);
    AVFilterContext *ctx = inlink->dst;
    DebandVTHead *h = ctx->priv;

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
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    AVHWFramesContext *in_frames = (AVHWFramesContext *)h->input_frames_ref->data;
    AVHWFramesContext *out_frames;
    enum AVPixelFormat out_fmt = h->out_fmt == AV_PIX_FMT_NONE ? in_frames->sw_format : h->out_fmt;
    enum AVColorRange range = ((AVVTFramesContext *)in_frames->hwctx)->color_range;
    int ret;

    // The range sets the code scale, the grain's neutral black, the output
    // scale and the pool's pixel format (420v or 420f), so fall back to the
    // negotiated one when the input frames context leaves it open.
    if (range == AVCOL_RANGE_UNSPECIFIED)
        range = inlink->color_range;

    h->in_desc  = av_pix_fmt_desc_get(in_frames->sw_format);
    h->out_desc = av_pix_fmt_desc_get(out_fmt);
    h->full_range = range == AVCOL_RANGE_JPEG;

    // Refuse what the kernel cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    if ((ret = check_format(ctx, h->in_desc,  "Input"))  < 0 ||
        (ret = check_format(ctx, h->out_desc, "Output")) < 0)
        return ret;
    if (h->out_desc->log2_chroma_w != h->in_desc->log2_chroma_w ||
        h->out_desc->log2_chroma_h != h->in_desc->log2_chroma_h ||
        av_pix_fmt_count_planes(out_fmt) != av_pix_fmt_count_planes(in_frames->sw_format) ||
        !av_map_videotoolbox_format_from_pixfmt2(out_fmt, h->full_range)) {
        av_log(ctx, AV_LOG_ERROR, "Cannot write %s from %s: the output must have the "
               "input's planes and chroma subsampling, and a VideoToolbox pixel format\n",
               h->out_desc->name, h->in_desc->name);
        return AVERROR(EINVAL);
    }
    for (int i = 0; i < h->in_desc->nb_components; i++) {
        if (h->in_desc->comp[i].plane != h->out_desc->comp[i].plane ||
            h->in_desc->comp[i].offset / ((h->in_desc->comp[i].depth + h->in_desc->comp[i].shift + 7) / 8) !=
            h->out_desc->comp[i].offset / ((h->out_desc->comp[i].depth + h->out_desc->comp[i].shift + 7) / 8)) {
            av_log(ctx, AV_LOG_ERROR, "%s and %s order their components differently\n",
                   h->in_desc->name, h->out_desc->name);
            return AVERROR(EINVAL);
        }
    }

    h->nb_planes = av_pix_fmt_count_planes(in_frames->sw_format);
    av_assert0(h->nb_planes <= MAX_PLANES);
    for (int i = 0; i < h->nb_planes; i++) {
        if (plane_layout(h->in_desc,  i, inlink->w, inlink->h, &h->pin[i])  < 0 ||
            plane_layout(h->out_desc, i, inlink->w, inlink->h, &h->pout[i]) < 0)
            return AVERROR(EINVAL);
        s->src_format[i] = plane_format(&h->pin[i]);
        s->dst_format[i] = plane_format(&h->pout[i]);
    }
    h->fused = h->nb_planes == 2 && h->fuse;
    h->passthrough = !h->r_iterations && h->r_grain <= 0.0f && out_fmt == in_frames->sw_format;
    h->frame_index = 0;

    if (h->passthrough) {
        av_log(ctx, AV_LOG_VERBOSE, "Nothing to do, frames pass through\n");
        av_buffer_unref(&l->hw_frames_ctx);
        l->hw_frames_ctx = av_buffer_ref(h->input_frames_ref);
        return l->hw_frames_ctx ? 0 : AVERROR(ENOMEM);
    }

    // The input's shift is a function constant, so the pipelines are built
    // here, once the format is known.
    ff_objc_release(&s->mtlPipelineFused);
    ff_objc_release(&s->mtlPipelineRG);
    ff_objc_release(&s->mtlPipelineR);
    s->mtlPipelineR = make_pipeline(ctx, @"deband_r");
    s->mtlPipelineRG = make_pipeline(ctx, @"deband_rg");
    s->mtlPipelineFused = make_pipeline(ctx, @"deband_fused");
    if (!s->mtlPipelineR || !s->mtlPipelineRG || !s->mtlPipelineFused)
        return AVERROR_EXTERNAL;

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
    out_frames->sw_format = out_fmt;
    out_frames->width     = inlink->w;
    out_frames->height    = inlink->h;
    ((AVVTFramesContext *)out_frames->hwctx)->color_range = range;

    ret = ff_filter_init_hw_frames(ctx, outlink, 10);
    if (ret < 0)
        return ret;

    ret = av_hwframe_ctx_init(l->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to initialise VideoToolbox frame "
               "context for output: %d\n", ret);
        return ret;
    }

    av_log(ctx, AV_LOG_VERBOSE, "%s -> %s, %d plane(s), %s\n", h->in_desc->name,
           h->out_desc->name, h->nb_planes, h->fused ? "one dispatch" : "one dispatch per plane");
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    if (@available(macOS 10.12, iOS 10.0, *)) {
        return do_config_output(outlink);
    } else {
        av_log(ctx, AV_LOG_ERROR, "debanditer_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

#define OFFSET(x) offsetof(DebandVTHead, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM
#define CONST(name, help, val, u) { name, help, 0, AV_OPT_TYPE_CONST, {.i64=val}, INT_MIN, INT_MAX, FLAGS, .unit = u }

static const AVOption debanditer_videotoolbox_options[] = {
    { "preset", "libplacebo render preset to take the deband settings from", OFFSET(preset),
      AV_OPT_TYPE_INT, {.i64 = PRESET_HIGH_QUALITY}, 0, PRESET_HIGH_QUALITY, FLAGS, .unit = "preset" },
    CONST("default",      "libplacebo's default preset: no debanding",       PRESET_DEFAULT,      "preset"),
    CONST("fast",         "libplacebo's fast preset: no debanding",          PRESET_FAST,         "preset"),
    CONST("high_quality", "libplacebo's high_quality preset: default deband", PRESET_HIGH_QUALITY, "preset"),
    { "iterations", "debanding steps per sample (-1: from the preset)", OFFSET(iterations),
      AV_OPT_TYPE_INT,   {.i64 = -1}, -1, 16, FLAGS },
    { "threshold",  "cut-off threshold (-1: from the preset)", OFFSET(threshold),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1000, FLAGS },
    { "radius",     "initial sampling radius (-1: from the preset)", OFFSET(radius),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1000, FLAGS },
    { "grain",      "extra noise (-1: from the preset)", OFFSET(grain),
      AV_OPT_TYPE_FLOAT, {.dbl = -1}, -1, 1000, FLAGS },
    { "temporal",   "change the sampling pattern every frame", OFFSET(temporal),
      AV_OPT_TYPE_BOOL,  {.i64 = 1}, 0, 1, FLAGS },
    { "format",     "output pixel format (default: the input's)", OFFSET(out_fmt),
      AV_OPT_TYPE_PIXEL_FMT, {.i64 = AV_PIX_FMT_NONE}, AV_PIX_FMT_NONE, INT_MAX, FLAGS },
    { "fuse",       "do both planes of a two-plane format in one dispatch (default: one per plane)", OFFSET(fuse),
      AV_OPT_TYPE_BOOL,  {.i64 = 0}, 0, 1, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(debanditer_videotoolbox);

static const AVFilterPad debanditer_videotoolbox_inputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .filter_frame  = filter_frame,
        .config_props  = config_input,
    },
};

static const AVFilterPad debanditer_videotoolbox_outputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .config_props  = config_output,
    },
};

const FFFilter ff_vf_debanditer_videotoolbox = {
    .p.name         = "debanditer_videotoolbox",
    .p.description  = NULL_IF_CONFIG_SMALL("Deband VideoToolbox frames with libplacebo's algorithm using Metal compute"),
    .p.priv_class   = &debanditer_videotoolbox_class,
    .priv_size      = DEBAND_VT_CTX_SIZE,
    .init           = debanditer_videotoolbox_init,
    .uninit         = debanditer_videotoolbox_uninit,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(debanditer_videotoolbox_inputs),
    FILTER_OUTPUTS(debanditer_videotoolbox_outputs),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

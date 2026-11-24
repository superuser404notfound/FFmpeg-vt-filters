/*
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *
 * BWDIF for VideoToolbox frames using Metal compute.
 *
 * Based on vf_yadif_videotoolbox.m; the frame handling is shared with every
 * yadif-family filter through yadif_common.c, and the kernel reproduces
 * bwdifdsp.c.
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
#include "metal/utils.h"
#include "yadif.h"
#include "libavutil/avassert.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/objc.h"

#include <assert.h>

extern const unsigned char ff_vf_bwdif_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_bwdif_videotoolbox_metallib_len;

typedef struct API_AVAILABLE(macos(10.11), ios(8.3)) BWDIFVTContext {
    YADIFContext yadif;

    AVBufferRef       *device_ref;
    AVBufferRef       *input_frames_ref;
    AVHWFramesContext *input_frames;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    id<MTLComputePipelineState> mtlPipeline;
    id<MTLFunction> mtlFunction;

    CVMetalTextureCacheRef textureCache;

    // The texture format of each plane, chosen in config_output.
    MTLPixelFormat plane_format[4];
} BWDIFVTContext API_AVAILABLE(macos(10.11), ios(8.3));

// Using sizeof(BWDIFVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in bwdif_videotoolbox_init behind a check)
#define BWDIF_VT_CTX_SIZE (sizeof(YADIFContext) + sizeof(void*) * 9 + sizeof(NSUInteger) * 4)

// Must match struct deintParams in metal/vf_bwdif_videotoolbox.metal.
struct mtlBwdifParams {
    uint parity;
    uint tff;
    uint field_end;
    uint shift;
    uint scale;
    int clip_max;
};

// All planes of a frame are encoded into one command buffer, so the frame
// goes to the GPU once and waits once.
static void encode_plane(AVFilterContext *ctx,
                         id<MTLComputeCommandEncoder> encoder,
                         id<MTLTexture> dst,
                         id<MTLTexture> prev,
                         id<MTLTexture> cur,
                         id<MTLTexture> next,
                         const AVComponentDescriptor *comp,
                         int parity,
                         int tff) API_AVAILABLE(macos(10.11), ios(8.3))
{
    BWDIFVTContext *s = ctx->priv;
    struct mtlBwdifParams params = {
        .parity = parity,
        .tff = tff,
        .field_end = s->yadif.current_field == YADIF_FIELD_END,
        .shift = comp->shift,
        .scale = comp->depth + comp->shift > 8 ? 0xFFFF : 0xFF,
        .clip_max = (1 << comp->depth) - 1,
    };

    [encoder setTexture:dst  atIndex:0];
    [encoder setTexture:prev atIndex:1];
    [encoder setTexture:cur  atIndex:2];
    [encoder setTexture:next atIndex:3];
    [encoder setBytes:&params length:sizeof(params) atIndex:4];
    ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlPipeline, encoder, dst.width, dst.height);
}

static int filter(AVFilterContext *ctx, AVFrame *dst,
                  int parity, int tff) API_AVAILABLE(macos(10.11), ios(8.3))
{
    BWDIFVTContext *s = ctx->priv;
    YADIFContext *y = &s->yadif;
    CVPixelBufferRef dst_buf = (CVPixelBufferRef)dst->data[3];
    // Four textures per plane, at most four planes. The GPU reads them until
    // the command buffer completes, so they are released after the wait.
    CVMetalTextureRef textures[16] = { NULL };
    int nb_textures = 0, ret = 0;

    @autoreleasepool {
        id<MTLCommandBuffer> buffer = s->mtlQueue.commandBuffer;
        id<MTLComputeCommandEncoder> encoder = buffer.computeCommandEncoder;

        if (!buffer || !encoder) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command buffer or encoder\n");
            return AVERROR_EXTERNAL;
        }

        for (int i = 0; i < y->csp->nb_components; i++) {
            const AVComponentDescriptor *comp = &y->csp->comp[i];
            MTLPixelFormat format = s->plane_format[comp->plane];
            CVMetalTextureRef *tex = &textures[nb_textures];

            if (comp->plane < i) {
                // We process planes as a whole, so don't reprocess
                // them for additional components
                continue;
            }

            tex[0] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, (CVPixelBufferRef)y->prev->data[3], i, format);
            tex[1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, (CVPixelBufferRef)y->cur->data[3], i, format);
            tex[2] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, (CVPixelBufferRef)y->next->data[3], i, format);
            tex[3] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, dst_buf, i, format);
            nb_textures += 4;

            if (!tex[0] || !tex[1] || !tex[2] || !tex[3]) {
                av_log(ctx, AV_LOG_ERROR, "Failed to create Metal texture for plane %d\n", i);
                ret = AVERROR_EXTERNAL;
                break;
            }

            encode_plane(ctx, encoder,
                         CVMetalTextureGetTexture(tex[3]),
                         CVMetalTextureGetTexture(tex[0]),
                         CVMetalTextureGetTexture(tex[1]),
                         CVMetalTextureGetTexture(tex[2]),
                         comp, parity, tff);
        }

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

    for (int i = 0; i < nb_textures; i++) {
        if (textures[i])
            CFRelease(textures[i]);
    }
    if (ret < 0)
        return ret;

    // The pool hands out the same pixel buffer again, and propagation only adds
    // keys, so an earlier frame's color tags would survive on an untagged one.
    CVBufferRemoveAllAttachments(dst_buf);
    CVBufferPropagateAttachments((CVPixelBufferRef)y->cur->data[3], dst_buf);
    // The output is progressive. yadif_common.c clears AV_FRAME_FLAG_INTERLACED,
    // and VideoToolbox encoders read the field layout off the pixel buffer.
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferFieldCountKey);
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferFieldDetailKey);
    CVBufferRemoveAttachment(dst_buf, kCVImageBufferChromaLocationBottomFieldKey);

    if (y->current_field == YADIF_FIELD_END) {
        y->current_field = YADIF_FIELD_NORMAL;
    }

    return 0;
}

static av_cold void do_uninit(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    BWDIFVTContext *s = ctx->priv;

    ff_yadif_uninit(ctx);

    av_buffer_unref(&s->device_ref);
    av_buffer_unref(&s->input_frames_ref);
    s->input_frames = NULL;

    ff_objc_release(&s->mtlFunction);
    ff_objc_release(&s->mtlPipeline);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}


static av_cold void bwdif_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.11, iOS 8.3, *)) {
        do_uninit(ctx);
    }
}

static av_cold int do_init(AVFilterContext *ctx) API_AVAILABLE(macos(10.11), ios(8.3))
{
    BWDIFVTContext *s = ctx->priv;
    NSError *err = nil;
    CVReturn ret;

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_bwdif_videotoolbox_metallib_data,
        ff_vf_bwdif_videotoolbox_metallib_len,
        nil,
        nil);
    if (!libData) {
        do_uninit(ctx);
        return AVERROR(ENOMEM);
    }
    s->mtlLibrary = [s->mtlDevice newLibraryWithData:libData error:&err];
    dispatch_release(libData);
    libData = nil;
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to load Metal library: %s\n", err.description.UTF8String);
        goto fail;
    }

    s->mtlFunction = [s->mtlLibrary newFunctionWithName:@"deint"];
    if (!s->mtlFunction) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal function!\n");
        goto fail;
    }

    s->mtlQueue = s->mtlDevice.newCommandQueue;
    if (!s->mtlQueue) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command queue!\n");
        goto fail;
    }

    s->mtlPipeline = [s->mtlDevice
        newComputePipelineStateWithFunction:s->mtlFunction
        error:&err];
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create Metal compute pipeline: %s\n", err.description.UTF8String);
        goto fail;
    }

    ret = CVMetalTextureCacheCreate(
        NULL,
        NULL,
        s->mtlDevice,
        NULL,
        &s->textureCache
    );
    if (ret != kCVReturnSuccess) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create CVMetalTextureCache: %d\n", ret);
        goto fail;
    }

    return 0;
fail:
    bwdif_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int bwdif_videotoolbox_init(AVFilterContext *ctx)
{
    if (@available(macOS 10.11, iOS 8.3, *)) {
        // Ensure we calculated BWDIF_VT_CTX_SIZE correctly
        static_assert(BWDIF_VT_CTX_SIZE == sizeof(BWDIFVTContext), "Incorrect BWDIF_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "bwdif_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int do_config_input(AVFilterLink *inlink) API_AVAILABLE(macos(10.11), ios(8.3))
{
    FilterLink *l = ff_filter_link(inlink);
    AVFilterContext *ctx = inlink->dst;
    BWDIFVTContext *s = ctx->priv;

    if (!l->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "A hardware frames reference is "
               "required to associate the processing device.\n");
        return AVERROR(EINVAL);
    }

    s->input_frames_ref = av_buffer_ref(l->hw_frames_ctx);
    if (!s->input_frames_ref) {
        av_log(ctx, AV_LOG_ERROR, "A input frames reference create "
               "failed.\n");
        return AVERROR(ENOMEM);
    }
    s->input_frames = (AVHWFramesContext*)s->input_frames_ref->data;

    return 0;
}

static int config_input(AVFilterLink *inlink)
{
    AVFilterContext *ctx = inlink->dst;
    if (@available(macOS 10.11, iOS 8.3, *)) {
        return do_config_input(inlink);
    } else {
        av_log(ctx, AV_LOG_ERROR, "bwdif_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int do_config_output(AVFilterLink *link) API_AVAILABLE(macos(10.11), ios(8.3))
{
    FilterLink *l = ff_filter_link(link);
    FilterLink *il = ff_filter_link(link->src->inputs[0]);
    AVHWFramesContext *output_frames, *input_frames;
    AVVTFramesContext *out_vt;
    const AVVTFramesContext *in_vt;
    AVFilterContext *ctx = link->src;
    BWDIFVTContext *s = ctx->priv;
    YADIFContext *y = &s->yadif;
    const AVPixFmtDescriptor *desc;
    int ret = 0;

    av_assert0(s->input_frames);

    // Refuse what the kernel cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    desc = av_pix_fmt_desc_get(s->input_frames->sw_format);
    if (!desc || !(desc->flags & AV_PIX_FMT_FLAG_PLANAR)) {
        av_log(ctx, AV_LOG_ERROR, "Pixel format %s is not planar, which is not supported\n",
               desc ? desc->name : "unknown");
        return AVERROR(ENOSYS);
    }
    for (int i = 0; i < desc->nb_components; i++) {
        const AVComponentDescriptor *comp = &desc->comp[i];
        int pixel_size = (comp->depth + comp->shift) / 8;
        int channels = pixel_size ? comp->step / pixel_size : 0;
        // The kernel does its integer math in floats, which is exact up to 10-bit samples.
        if (comp->depth > 10) {
            av_log(ctx, AV_LOG_ERROR, "Pixel format %s is deeper than 10 bits, which is not supported\n",
                   desc->name);
            return AVERROR(ENOSYS);
        }
        if (pixel_size < 1 || pixel_size > 2 || channels < 1 || channels > 2) {
            av_log(ctx, AV_LOG_ERROR, "Unsupported pixel format: %s\n", desc->name);
            return AVERROR(ENOSYS);
        }
        if (pixel_size == 1)
            s->plane_format[comp->plane] = channels == 1 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm;
        else
            s->plane_format[comp->plane] = channels == 1 ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm;
    }
    // The kernel reads up to four rows away and mirrors at most three, as vf_bwdif.c does.
    if (AV_CEIL_RSHIFT(ctx->inputs[0]->w, desc->log2_chroma_w) < 3 ||
        AV_CEIL_RSHIFT(ctx->inputs[0]->h, desc->log2_chroma_h) < 4) {
        av_log(ctx, AV_LOG_ERROR, "Video with planes less than 3 columns or 4 lines is not supported\n");
        return AVERROR(EINVAL);
    }

    s->device_ref = av_buffer_ref(s->input_frames->device_ref);
    if (!s->device_ref) {
        av_log(ctx, AV_LOG_ERROR, "A device reference create "
               "failed.\n");
        return AVERROR(ENOMEM);
    }

    l->hw_frames_ctx = av_hwframe_ctx_alloc(s->device_ref);
    if (!l->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create HW frame context "
               "for output.\n");
        ret = AVERROR(ENOMEM);
        goto exit;
    }

    input_frames = (AVHWFramesContext*)il->hw_frames_ctx->data;
    output_frames = (AVHWFramesContext*)l->hw_frames_ctx->data;

    output_frames->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    output_frames->sw_format = s->input_frames->sw_format;
    output_frames->width     = ctx->inputs[0]->w;
    output_frames->height    = ctx->inputs[0]->h;
    out_vt = output_frames->hwctx;
    in_vt  = input_frames->hwctx;
    // The range picks the pool's pixel format (420v or 420f), so fall back
    // to the negotiated one when the input frames context leaves it open.
    out_vt->color_range = in_vt->color_range;
    if (out_vt->color_range == AVCOL_RANGE_UNSPECIFIED)
        out_vt->color_range = ctx->inputs[0]->color_range;

    ret = ff_filter_init_hw_frames(ctx, link, 10);
    if (ret < 0)
        goto exit;

    ret = av_hwframe_ctx_init(l->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to initialise VideoToolbox frame "
               "context for output: %d\n", ret);
        goto exit;
    }

    ret = ff_yadif_config_output_common(link);
    if (ret < 0)
        goto exit;

    y->csp = av_pix_fmt_desc_get(output_frames->sw_format);
    y->filter = filter;

exit:
    return ret;
}

static int config_output(AVFilterLink *link)
{
    AVFilterContext *ctx = link->src;
    if (@available(macOS 10.11, iOS 8.3, *)) {
        return do_config_output(link);
    } else {
        av_log(ctx, AV_LOG_ERROR, "bwdif_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM
#define CONST(name, help, val, unit) { name, help, 0, AV_OPT_TYPE_CONST, {.i64=val}, INT_MIN, INT_MAX, FLAGS, unit }

static const AVOption bwdif_videotoolbox_options[] = {
    #define OFFSET(x) offsetof(YADIFContext, x)
    { "mode",   "specify the interlacing mode", OFFSET(mode), AV_OPT_TYPE_INT, {.i64=YADIF_MODE_SEND_FIELD}, 0, 1, FLAGS, .unit = "mode"},
    CONST("send_frame", "send one frame for each frame", YADIF_MODE_SEND_FRAME, "mode"),
    CONST("send_field", "send one frame for each field", YADIF_MODE_SEND_FIELD, "mode"),

    { "parity", "specify the assumed picture field parity", OFFSET(parity), AV_OPT_TYPE_INT, {.i64=YADIF_PARITY_AUTO}, -1, 1, FLAGS, .unit = "parity" },
    CONST("tff",  "assume top field first",    YADIF_PARITY_TFF,  "parity"),
    CONST("bff",  "assume bottom field first", YADIF_PARITY_BFF,  "parity"),
    CONST("auto", "auto detect parity",        YADIF_PARITY_AUTO, "parity"),

    { "deint", "specify which frames to deinterlace", OFFSET(deint), AV_OPT_TYPE_INT, {.i64=YADIF_DEINT_ALL}, 0, 1, FLAGS, .unit = "deint" },
    CONST("all",        "deinterlace all frames",                       YADIF_DEINT_ALL,        "deint"),
    CONST("interlaced", "only deinterlace frames marked as interlaced", YADIF_DEINT_INTERLACED, "deint"),
    #undef OFFSET

    { NULL }
};

AVFILTER_DEFINE_CLASS(bwdif_videotoolbox);

static const AVFilterPad bwdif_videotoolbox_inputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .filter_frame  = ff_yadif_filter_frame,
        .config_props  = config_input,
    },
};

static const AVFilterPad bwdif_videotoolbox_outputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .request_frame = ff_yadif_request_frame,
        .config_props  = config_output,
    },
};

const FFFilter ff_vf_bwdif_videotoolbox = {
    .p.name         = "bwdif_videotoolbox",
    .p.description  = NULL_IF_CONFIG_SMALL("BWDIF for VideoToolbox frames using Metal compute"),
    .p.priv_class   = &bwdif_videotoolbox_class,
    .p.flags        = AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL,
    .priv_size      = BWDIF_VT_CTX_SIZE,
    .init           = bwdif_videotoolbox_init,
    .uninit         = bwdif_videotoolbox_uninit,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(bwdif_videotoolbox_inputs),
    FILTER_OUTPUTS(bwdif_videotoolbox_outputs),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};

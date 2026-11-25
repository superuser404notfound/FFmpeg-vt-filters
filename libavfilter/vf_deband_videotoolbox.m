/*
 * Copyright (c) 2015 Niklas Haas
 * Copyright (c) 2015 Paul B Mahol
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 * Copyright (c) 2026 Michael Connelly
 *
 * Debanding for VideoToolbox frames using Metal compute.
 *
 * A GPU twin of vf_deband.c: the same options, defaults and output, on
 * VideoToolbox frames. The offset table is built with vf_deband.c's own code
 * (frand() and the loop of its config_input()) and the kernels do its integer
 * arithmetic, so the output is that of deband on the matching planar format
 * (yuv420p for nv12, yuv420p10le for p010, ...). The filter plumbing follows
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
 *
 * frand(), the offset table and the options are from vf_deband.c, which is
 * under the following license:
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "filters.h"
#include "video.h"
#include "metal/utils.h"
#include "libavutil/avassert.h"
#include "libavutil/common.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include <assert.h>
#include <math.h>

extern const unsigned char ff_vf_deband_videotoolbox_metallib_data[];
extern const unsigned int ff_vf_deband_videotoolbox_metallib_len;

#define MAX_PLANES 3

// Must match struct debandParams in metal/vf_deband_videotoolbox.metal.
struct mtlDebandParams {
    uint32_t width;
    uint32_t height;
    uint32_t table_width;
    uint32_t shift;
    uint32_t blur;
    int32_t  thr[3];
};

/* Everything that is not an Objective-C or Metal type. The options come first,
 * with vf_deband.c's names, types, ranges and defaults. */
typedef struct DebandVTHead {
    const AVClass *class;

    int coupling;
    float threshold[4];
    int range;
    int blur;
    float direction;

    AVBufferRef *input_frames_ref;
    const AVPixFmtDescriptor *desc;
    int nb_planes;
    int planewidth[MAX_PLANES];
    int planeheight[MAX_PLANES];
    int thr[MAX_PLANES];
    /* For each plane, the components of its first and second channel. */
    int comp_index[MAX_PLANES][2];
} DebandVTHead;

typedef struct API_AVAILABLE(macos(10.11), ios(8.3)) DebandVTContext {
    DebandVTHead h;

    id<MTLDevice> mtlDevice;
    id<MTLLibrary> mtlLibrary;
    id<MTLCommandQueue> mtlQueue;
    id<MTLComputePipelineState> mtlPlane;
    id<MTLComputePipelineState> mtlCoupled;
    id<MTLBuffer> mtlTable; // short2 offsets over the luma size

    CVMetalTextureCacheRef textureCache;

    // The texture format of each plane, chosen in config_output.
    MTLPixelFormat plane_format[MAX_PLANES];
} DebandVTContext API_AVAILABLE(macos(10.11), ios(8.3));

// Using sizeof(DebandVTContext) outside of an availability check will error
// if we're targeting an older OS version, so we need to calculate the size ourselves
// (we'll statically verify it's correct in deband_videotoolbox_init behind a check)
#define DEBAND_VT_CTX_SIZE (sizeof(DebandVTHead) + sizeof(void*) * 7 + sizeof(NSUInteger) * MAX_PLANES)

/* vf_deband.c's frand(), unchanged. */
static float frand(int x, int y)
{
    const float r = sinf(x * 12.9898f + y * 78.233f) * 43758.545f;

    return r - floorf(r);
}

/* The VideoToolbox formats whose planar twin deband takes. */
static int is_supported(enum AVPixelFormat fmt)
{
    switch (fmt) {
    case AV_PIX_FMT_NV12: case AV_PIX_FMT_YUV420P: case AV_PIX_FMT_P010:
    case AV_PIX_FMT_NV16: case AV_PIX_FMT_P210:    case AV_PIX_FMT_P216:
    case AV_PIX_FMT_NV24: case AV_PIX_FMT_P410:    case AV_PIX_FMT_P416:
        return 1;
    default:
        return 0;
    }
}

/*
 * vf_deband.c's config_input(): the thresholds and the offset table, written
 * into the Metal buffer. The table is over the luma size, row stride the luma
 * width, as in vf_deband.c.
 *
 * The offsets are stored as short2 and saturated to the int16 range. Every
 * reference position is clamped to its plane, and config_output refuses
 * planes of 32768 samples or more, so an offset past +-32767 reaches the same
 * edge sample as the saturated one: the output is that of vf_deband.c for any
 * range it accepts.
 */
static void setup(AVFilterContext *ctx, int16_t *table)
{
    DebandVTHead *h = ctx->priv;
    const float direction = h->direction;
    const int range = h->range;

    for (int p = 0; p < h->nb_planes; p++) {
        for (int c = 0; c < 2; c++) {
            const int i = h->comp_index[p][c];
            if (i >= 0)
                h->thr[i] = ((1 << h->desc->comp[i].depth) - 1) * h->threshold[i];
        }
    }

    for (int y = 0; y < h->planeheight[0]; y++) {
        for (int x = 0; x < h->planewidth[0]; x++) {
            const float r = frand(x, y);
            const float dir = direction < 0 ? -direction : r * direction;
            const int dist = range < 0 ? -range : r * range;
            int16_t *e = &table[2 * (y * h->planewidth[0] + x)];

            e[0] = av_clip_int16((int)(cosf(dir) * dist));
            e[1] = av_clip_int16((int)(sinf(dir) * dist));
        }
    }
}

static int do_filter_frame(AVFilterLink *inlink, AVFrame *in) API_AVAILABLE(macos(10.11), ios(8.3))
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    CVMetalTextureRef textures[2 * MAX_PLANES] = { NULL };
    AVFrame *out;
    int ret = 0;

    out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }
    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;

    for (int p = 0; p < h->nb_planes; p++) {
        textures[2 * p]     = ff_metal_texture_from_pixbuf(ctx, s->textureCache, (CVPixelBufferRef)out->data[3],
                                                           p, s->plane_format[p]);
        textures[2 * p + 1] = ff_metal_texture_from_pixbuf(ctx, s->textureCache, (CVPixelBufferRef)in->data[3],
                                                           p, s->plane_format[p]);
        if (!textures[2 * p] || !textures[2 * p + 1]) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create Metal texture for plane %d\n", p);
            ret = AVERROR_EXTERNAL;
            goto fail;
        }
    }

    // commandBuffer and computeCommandEncoder return autoreleased (+0) objects and
    // this file is built without ARC, so the pool pop is their only release.
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = s->mtlQueue.commandBuffer;
        id<MTLComputeCommandEncoder> encoder = buffer.computeCommandEncoder;
        struct mtlDebandParams params;

        if (!buffer || !encoder) {
            av_log(ctx, AV_LOG_ERROR, "Failed to create Metal command buffer or encoder\n");
            ret = AVERROR_EXTERNAL;
        } else {
            [encoder setBuffer:s->mtlTable offset:0 atIndex:0];
            if (h->coupling) {
                // Two-plane 4:4:4: luma, then CbCr; config_output allows nothing else.
                params = (struct mtlDebandParams) {
                    .width       = h->planewidth[0],
                    .height      = h->planeheight[0],
                    .table_width = h->planewidth[0],
                    .shift       = h->desc->comp[0].shift,
                    .blur        = h->blur,
                    .thr         = { h->thr[0], h->thr[1], h->thr[2] },
                };
                for (int i = 0; i < 4; i++)
                    [encoder setTexture:CVMetalTextureGetTexture(textures[i]) atIndex:i];
                [encoder setBytes:&params length:sizeof(params) atIndex:1];
                ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlCoupled, encoder,
                                                  params.width, params.height);
            } else {
                for (int p = 0; p < h->nb_planes; p++) {
                    const int c0 = h->comp_index[p][0], c1 = h->comp_index[p][1];
                    params = (struct mtlDebandParams) {
                        .width       = h->planewidth[p],
                        .height      = h->planeheight[p],
                        .table_width = h->planewidth[0],
                        .shift       = h->desc->comp[c0].shift,
                        .blur        = h->blur,
                        .thr         = { h->thr[c0], c1 >= 0 ? h->thr[c1] : 0, 0 },
                    };
                    [encoder setTexture:CVMetalTextureGetTexture(textures[2 * p])     atIndex:0];
                    [encoder setTexture:CVMetalTextureGetTexture(textures[2 * p + 1]) atIndex:1];
                    [encoder setBytes:&params length:sizeof(params) atIndex:1];
                    ff_metal_compute_encoder_dispatch(s->mtlDevice, s->mtlPlane, encoder,
                                                      params.width, params.height);
                }
            }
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

fail:
    for (int i = 0; i < 2 * MAX_PLANES; i++)
        if (textures[i])
            CFRelease(textures[i]);
    if (ret < 0) {
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
    }

    // Same format in and out, so every attachment of the input still applies.
    // The pool hands out the same pixel buffer again, and propagation only adds
    // keys, so an earlier frame's color tags would survive on an untagged one.
    CVBufferRemoveAllAttachments((CVPixelBufferRef)out->data[3]);
    CVBufferPropagateAttachments((CVPixelBufferRef)in->data[3], (CVPixelBufferRef)out->data[3]);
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
    DebandVTContext *s = ctx->priv;

    av_buffer_unref(&s->h.input_frames_ref);

    ff_objc_release(&s->mtlTable);
    ff_objc_release(&s->mtlCoupled);
    ff_objc_release(&s->mtlPlane);
    ff_objc_release(&s->mtlQueue);
    ff_objc_release(&s->mtlLibrary);
    ff_objc_release(&s->mtlDevice);

    if (s->textureCache) {
        CFRelease(s->textureCache);
        s->textureCache = NULL;
    }
}

static av_cold void deband_videotoolbox_uninit(AVFilterContext *ctx)
{
    if (@available(macOS 10.11, iOS 8.3, *)) {
        do_uninit(ctx);
    }
}

static id<MTLComputePipelineState> make_pipeline(AVFilterContext *ctx, NSString *name)
    API_AVAILABLE(macos(10.11), ios(8.3))
{
    DebandVTContext *s = ctx->priv;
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
    DebandVTContext *s = ctx->priv;
    NSError *err = nil;
    CVReturn ret;

    s->mtlDevice = MTLCreateSystemDefaultDevice();
    if (!s->mtlDevice) {
        av_log(ctx, AV_LOG_ERROR, "Unable to find Metal device\n");
        goto fail;
    }

    av_log(ctx, AV_LOG_INFO, "Using Metal device: %s\n", s->mtlDevice.name.UTF8String);

    dispatch_data_t libData = dispatch_data_create(
        ff_vf_deband_videotoolbox_metallib_data,
        ff_vf_deband_videotoolbox_metallib_len,
        nil,
        nil);
    s->mtlLibrary = [s->mtlDevice newLibraryWithData:libData error:&err];
    dispatch_release(libData);
    libData = nil;
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to load Metal library: %s\n", err.description.UTF8String);
        goto fail;
    }

    s->mtlPlane   = make_pipeline(ctx, @"deband_plane");
    s->mtlCoupled = make_pipeline(ctx, @"deband_coupled");
    if (!s->mtlPlane || !s->mtlCoupled)
        goto fail;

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
    deband_videotoolbox_uninit(ctx);
    return AVERROR_EXTERNAL;
}

static av_cold int deband_videotoolbox_init(AVFilterContext *ctx)
{
    if (@available(macOS 10.11, iOS 8.3, *)) {
        // Ensure we calculated DEBAND_VT_CTX_SIZE correctly
        static_assert(DEBAND_VT_CTX_SIZE == sizeof(DebandVTContext), "Incorrect DEBAND_VT_CTX_SIZE value!");
        return do_init(ctx);
    } else {
        av_log(ctx, AV_LOG_ERROR, "deband_videotoolbox is unavailable on this OS version\n");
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
    if (!h->input_frames_ref) {
        av_log(ctx, AV_LOG_ERROR, "A input frames reference create "
               "failed.\n");
        return AVERROR(ENOMEM);
    }

    return 0;
}

static int do_config_output(AVFilterLink *outlink) API_AVAILABLE(macos(10.11), ios(8.3))
{
    FilterLink *l = ff_filter_link(outlink);
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    AVHWFramesContext *in_frames, *out_frames;
    AVVTFramesContext *out_vt;
    const AVVTFramesContext *in_vt;
    enum AVPixelFormat fmt;
    size_t table_size;
    int ret;

    av_assert0(h->input_frames_ref);
    in_frames = (AVHWFramesContext *)h->input_frames_ref->data;
    fmt = in_frames->sw_format;
    h->desc = av_pix_fmt_desc_get(fmt);

    // Refuse what the kernels cannot run before an output pool is allocated, so the
    // graph fails at configuration instead of on every frame.
    if (!is_supported(fmt)) {
        av_log(ctx, AV_LOG_ERROR, "Pixel format %s is not supported\n", av_get_pix_fmt_name(fmt));
        return AVERROR(ENOSYS);
    }
    if (h->coupling && (h->desc->log2_chroma_w || h->desc->log2_chroma_h)) {
        // deband only offers 4:4:4 formats with coupling.
        av_log(ctx, AV_LOG_ERROR, "coupling needs a pixel format without chroma subsampling\n");
        return AVERROR(EINVAL);
    }
    // The saturated offsets of setup() are exact only for planes under 32768 samples.
    if (inlink->w > 32767 || inlink->h > 32767) {
        av_log(ctx, AV_LOG_ERROR, "Frames of %dx%d are not supported\n", inlink->w, inlink->h);
        return AVERROR(ENOSYS);
    }

    h->nb_planes = av_pix_fmt_count_planes(fmt);
    av_assert0(h->nb_planes <= MAX_PLANES);
    for (int p = 0; p < h->nb_planes; p++) {
        const int chroma = p > 0;
        int pixel_size = 0, channels = 0;

        h->comp_index[p][0] = h->comp_index[p][1] = -1;
        for (int i = 0; i < h->desc->nb_components; i++) {
            const AVComponentDescriptor *comp = &h->desc->comp[i];
            if (comp->plane != p)
                continue;
            pixel_size = (comp->depth + comp->shift + 7) / 8;
            channels   = comp->step / pixel_size;
            h->comp_index[p][comp->offset / pixel_size] = i;
        }
        h->planewidth[p]  = chroma ? AV_CEIL_RSHIFT(inlink->w, h->desc->log2_chroma_w) : inlink->w;
        h->planeheight[p] = chroma ? AV_CEIL_RSHIFT(inlink->h, h->desc->log2_chroma_h) : inlink->h;
        if (pixel_size == 1)
            s->plane_format[p] = channels == 1 ? MTLPixelFormatR8Uint : MTLPixelFormatRG8Uint;
        else
            s->plane_format[p] = channels == 1 ? MTLPixelFormatR16Uint : MTLPixelFormatRG16Uint;
    }

    table_size = (size_t)h->planewidth[0] * h->planeheight[0] * 2 * sizeof(int16_t);
    ff_objc_release(&s->mtlTable);
    // MTLResourceCPUCacheModeDefaultCache is 0, the same options as
    // MTLResourceStorageModeShared, without that constant's iOS 9 requirement.
    s->mtlTable = [s->mtlDevice newBufferWithLength:table_size options:MTLResourceCPUCacheModeDefaultCache];
    if (!s->mtlTable) {
        av_log(ctx, AV_LOG_ERROR, "Failed to allocate the offset table\n");
        return AVERROR(ENOMEM);
    }
    setup(ctx, s->mtlTable.contents);

    l->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames->device_ref);
    if (!l->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Failed to create HW frame context "
               "for output.\n");
        return AVERROR(ENOMEM);
    }

    out_frames = (AVHWFramesContext *)l->hw_frames_ctx->data;
    out_frames->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_frames->sw_format = fmt;
    out_frames->width     = inlink->w;
    out_frames->height    = inlink->h;
    out_vt = out_frames->hwctx;
    in_vt  = in_frames->hwctx;
    // The range picks the pool's pixel format (420v or 420f), so fall back
    // to the negotiated one when the input frames context leaves it open.
    out_vt->color_range = in_vt->color_range;
    if (out_vt->color_range == AVCOL_RANGE_UNSPECIFIED)
        out_vt->color_range = inlink->color_range;

    ret = ff_filter_init_hw_frames(ctx, outlink, 10);
    if (ret < 0)
        return ret;

    ret = av_hwframe_ctx_init(l->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to initialise VideoToolbox frame "
               "context for output: %d\n", ret);
        return ret;
    }

    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    if (@available(macOS 10.11, iOS 8.3, *)) {
        return do_config_output(outlink);
    } else {
        av_log(ctx, AV_LOG_ERROR, "deband_videotoolbox is unavailable on this OS version\n");
        return AVERROR(ENOSYS);
    }
}

static int do_process_command(AVFilterContext *ctx, const char *cmd, const char *args,
                              char *res, int res_len, int flags) API_AVAILABLE(macos(10.11), ios(8.3))
{
    DebandVTContext *s = ctx->priv;
    DebandVTHead *h = &s->h;
    int ret = ff_filter_process_command(ctx, cmd, args, res, res_len, flags);

    if (ret < 0)
        return ret;
    // Before the graph is configured there is no format and no table yet;
    // config_output builds both from the options.
    if (!s->mtlTable)
        return 0;

    // As vf_deband.c's process_command().
    if (h->coupling && (h->desc->log2_chroma_w || h->desc->log2_chroma_h)) {
        av_log(ctx, AV_LOG_ERROR, "coupling needs a pixel format without chroma subsampling\n");
        h->coupling = 0;
        return AVERROR(EINVAL);
    }

    // The previous frame's command buffer has completed, so the table is free to rewrite.
    setup(ctx, s->mtlTable.contents);
    return 0;
}

static int process_command(AVFilterContext *ctx, const char *cmd, const char *args,
                           char *res, int res_len, int flags)
{
    if (@available(macOS 10.11, iOS 8.3, *))
        return do_process_command(ctx, cmd, args, res, res_len, flags);
    return AVERROR(ENOSYS);
}

#define OFFSET(x) offsetof(DebandVTHead, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM|AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_RUNTIME_PARAM

/* vf_deband.c's options, unchanged. */
static const AVOption deband_videotoolbox_options[] = {
    { "1thr",      "set 1st plane threshold", OFFSET(threshold[0]), AV_OPT_TYPE_FLOAT, {.dbl=0.02},  0.00003,     0.5, FLAGS },
    { "2thr",      "set 2nd plane threshold", OFFSET(threshold[1]), AV_OPT_TYPE_FLOAT, {.dbl=0.02},  0.00003,     0.5, FLAGS },
    { "3thr",      "set 3rd plane threshold", OFFSET(threshold[2]), AV_OPT_TYPE_FLOAT, {.dbl=0.02},  0.00003,     0.5, FLAGS },
    { "4thr",      "set 4th plane threshold", OFFSET(threshold[3]), AV_OPT_TYPE_FLOAT, {.dbl=0.02},  0.00003,     0.5, FLAGS },
    { "range",     "set range",               OFFSET(range),        AV_OPT_TYPE_INT,   {.i64=16},    INT_MIN, INT_MAX, FLAGS },
    { "r",         "set range",               OFFSET(range),        AV_OPT_TYPE_INT,   {.i64=16},    INT_MIN, INT_MAX, FLAGS },
    { "direction", "set direction",           OFFSET(direction),    AV_OPT_TYPE_FLOAT, {.dbl=2*M_PI},-2*M_PI,  2*M_PI, FLAGS },
    { "d",         "set direction",           OFFSET(direction),    AV_OPT_TYPE_FLOAT, {.dbl=2*M_PI},-2*M_PI,  2*M_PI, FLAGS },
    { "blur",      "set blur",                OFFSET(blur),         AV_OPT_TYPE_BOOL,  {.i64=1},           0,       1, FLAGS },
    { "b",         "set blur",                OFFSET(blur),         AV_OPT_TYPE_BOOL,  {.i64=1},           0,       1, FLAGS },
    { "coupling",  "set plane coupling",      OFFSET(coupling),     AV_OPT_TYPE_BOOL,  {.i64=0},           0,       1, FLAGS },
    { "c",         "set plane coupling",      OFFSET(coupling),     AV_OPT_TYPE_BOOL,  {.i64=0},           0,       1, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(deband_videotoolbox);

static const AVFilterPad deband_videotoolbox_inputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .filter_frame  = filter_frame,
        .config_props  = config_input,
    },
};

static const AVFilterPad deband_videotoolbox_outputs[] = {
    {
        .name          = "default",
        .type          = AVMEDIA_TYPE_VIDEO,
        .config_props  = config_output,
    },
};

const FFFilter ff_vf_deband_videotoolbox = {
    .p.name          = "deband_videotoolbox",
    .p.description   = NULL_IF_CONFIG_SMALL("Deband VideoToolbox frames using Metal compute"),
    .p.priv_class    = &deband_videotoolbox_class,
    .priv_size       = DEBAND_VT_CTX_SIZE,
    .init            = deband_videotoolbox_init,
    .uninit          = deband_videotoolbox_uninit,
    .process_command = process_command,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(deband_videotoolbox_inputs),
    FILTER_OUTPUTS(deband_videotoolbox_outputs),
    .flags_internal  = FF_FILTER_FLAG_HWFRAME_AWARE,
};

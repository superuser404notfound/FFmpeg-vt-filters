/*
 * Chroma upsampling (4:2:0 to 4:4:4) for VideoToolbox frames, as a Metal
 * compute kernel.
 *
 * The sampling follows libplacebo's scalers (src/shaders/sampling.c, by
 * Niklas Haas and the libplacebo contributors, LGPL-2.1-or-later; checked
 * against libplacebo 7.387.0): separable filters as
 * pl_shader_sample_ortho2 (a vertical pass, then a horizontal pass, each with
 * its own anti-ringing clamp), polar (EWA) filters as pl_shader_sample_polar,
 * including its anti-ringing. The weights come from chroma_weights.c, which
 * ports libplacebo's filter definitions.
 *
 * The texture plumbing follows libavfilter/metal/vf_yadif_videotoolbox.metal:
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *               2020 Stefan Dyulgerov <stefan.dyulgerov@gmail.com>
 *
 * Copyright (c) 2026 Michael Connelly
 *
 * Changes from libplacebo: the weights are exact per phase instead of read
 * from a 256-entry lookup texture; both passes of a separable filter run in
 * one dispatch with float32 intermediates (libplacebo writes the vertical
 * pass to a framebuffer); the result is rounded to the output's integer grid
 * here, without dither (dither is a separate, later stage).
 *
 * One thread handles one chroma sample of the input and writes the 2x2 block
 * of output samples it covers, luma (copied, depth-converted) and both chroma
 * channels, so both planes of a frame are one dispatch.
 *
 * Precision: samples are read back as integers, filtered in float32 and
 * rounded once. A float32 has a 24-bit significand, so for samples of up to
 * 16 bits the filter's rounding error stays below 2^-7 of a code value; the
 * result is the correctly rounded double-precision value except for rare
 * samples that land within that distance of a rounding boundary.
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

#include <metal_stdlib>
#include <metal_texture>

using namespace metal;

/* Specialisation, set when the pipeline is built. */
constant bool POLAR    [[function_constant(0)]];
constant int  NTAPS    [[function_constant(1)]]; /* 2 * bound, at most 10 */
constant bool PLANAR   [[function_constant(2)]]; /* Cb and Cr in two textures */
constant bool ANTIRING [[function_constant(3)]];

/* Largest NTAPS, CHROMA_MAX_TAPS in chroma_weights.h. Function constants
 * cannot size arrays, so the arrays take the maximum and the loops NTAPS. */
#define MAX_TAPS 10

/*
 * Must match struct ChromaKernelParams in chroma_weights.h.
 *
 * csize:     chroma plane size of the input.
 * lsize:     luma size, which is the output size of every plane.
 * in_scale:  largest container value of the input (255 or 65535).
 * in_unshift: 2^-shift of the input (1/64 for p010), computed exactly on the
 *            CPU, so unpacking multiplies by a power of two and does not
 *            depend on a GPU reciprocal.
 * out_mul:   code value to output texel, 2^out_shift / out_scale.
 * depth_mul: 2^(out_depth - in_depth).
 * out_max:   largest output code, (1 << out_depth) - 1.
 * norm:      1 / ((1 << in_depth) - 1), for the polar anti-ringing.
 * antiring:  strength, 0 to 1.
 * xstart, ystart: first tap of each output phase, relative to the chroma
 *            sample the thread owns (chroma_weights.h).
 * xoff, yoff: the phase whose taps start one sample later (0 or 1 each).
 */
struct ChromaParams {
    uint2 csize;
    uint2 lsize;
    float in_scale;
    float in_unshift;
    float out_mul;
    float depth_mul;
    float out_max;
    float norm;
    float antiring;
    int   xstart0;
    int   ystart0;
    int   xoff1;
    int   yoff1;
};

/*
 * Weight layout (setBytes, float):
 *   separable: wx[2][N], wy[2][N], arx[2][N], ary[2][N]
 *   polar:     wp[4][N * N], arp[4][N * N]   (phase index py * 2 + px)
 */

typedef texture2d<float, access::read>  src_tex;
typedef texture2d<float, access::write> dst_tex;

/* Reads chroma samples back as the integers the CPU sees, clamped to the
 * plane's edge (libplacebo samples with clamp-to-edge). */
struct ChromaLoader {
    src_tex c0;
    src_tex c1;
    int2 last;
    float scale;
    float unshift;

    float2 operator()(int x, int y) const
    {
        uint2 pos = uint2(clamp(int2(x, y), int2(0), last));
        float2 v;
        if (PLANAR)
            v = float2(c0.read(pos).x, c1.read(pos).x);
        else
            v = c0.read(pos).xy;
        return floor(rint(v * scale) * unshift);
    }
};

/*
 * The four outputs of chroma sample (i, j), in input code units, before
 * rounding: out[py * 2 + px] is output sample (2i + px, 2j + py).
 * Kept free of texture writes so a fused stage (chroma straight into a
 * YCbCr to RGB conversion) can call it with its own loader.
 */
template <typename Loader>
static inline void chroma_quad_ortho(thread const Loader& load, int i, int j,
                                     constant ChromaParams& p,
                                     constant float* w, thread float2 out[4])
{
    constant float* wx  = w;
    constant float* wy  = w + 2 * NTAPS;
    constant float* arx = w + 4 * NTAPS;
    constant float* ary = w + 6 * NTAPS;

    /* Both phases need NTAPS + 1 columns at most; the second phase starts
     * xoff1 columns later. Vertical pass first, as libplacebo.
     * The anti-ringing bounds start at lo = 1e9, hi = 0, as libplacebo's
     * shader: a pass over negative values (an undershoot below code 0 in the
     * vertical pass) clamps against 0. Kept for parity. */
    float2 col[2][MAX_TAPS + 1];
    const int x0 = i + p.xstart0;
    for (int k = 0; k <= NTAPS; k++) {
        for (int py = 0; py < 2; py++) {
            const int y0 = j + p.ystart0 + (py ? p.yoff1 : 0);
            float2 acc = float2(0.0f), lo = float2(1e9f), hi = float2(0.0f);
            for (int m = 0; m < NTAPS; m++) {
                float2 c = load(x0 + k, y0 + m);
                acc = fma(float2(wy[py * NTAPS + m]), c, acc);
                if (ANTIRING && ary[py * NTAPS + m] != 0.0f) {
                    lo = min(lo, c);
                    hi = max(hi, c);
                }
            }
            if (ANTIRING)
                acc = mix(acc, clamp(acc, lo, hi), p.antiring);
            col[py][k] = acc;
        }
    }

    for (int py = 0; py < 2; py++) {
        for (int px = 0; px < 2; px++) {
            const bool shifted = px && p.xoff1;
            float2 acc = float2(0.0f), lo = float2(1e9f), hi = float2(0.0f);
            for (int m = 0; m < NTAPS; m++) {
                float2 c = shifted ? col[py][m + 1] : col[py][m];
                acc = fma(float2(wx[px * NTAPS + m]), c, acc);
                if (ANTIRING && arx[px * NTAPS + m] != 0.0f) {
                    lo = min(lo, c);
                    hi = max(hi, c);
                }
            }
            if (ANTIRING)
                acc = mix(acc, clamp(acc, lo, hi), p.antiring);
            out[py * 2 + px] = acc;
        }
    }
}

static inline float2 pow32(float2 v)
{
    v = v * v; v = v * v; v = v * v; v = v * v; v = v * v;
    return v;
}

template <typename Loader>
static inline void chroma_quad_polar(thread const Loader& load, int i, int j,
                                     constant ChromaParams& p,
                                     constant float* w, thread float2 out[4])
{
    constant float* wp  = w;
    constant float* arp = w + 4 * NTAPS * NTAPS;

    float2 acc[4];
    float2 ar_lo[4], ar_hi[4], ws_lo[4], ws_hi[4];
    for (int q = 0; q < 4; q++) {
        acc[q] = float2(0.0f);
        ar_lo[q] = ar_hi[q] = ws_lo[q] = ws_hi[q] = float2(0.0f);
    }

    const int x0 = i + p.xstart0, y0 = j + p.ystart0;
    for (int gy = 0; gy <= NTAPS; gy++) {
        for (int gx = 0; gx <= NTAPS; gx++) {
            const float2 c = load(x0 + gx, y0 + gy);
            float2 cc_lo, cc_hi;
            if (ANTIRING) {
                cc_hi = c * p.norm;
                cc_lo = 1.0f - cc_hi;
            }
            for (int q = 0; q < 4; q++) {
                const int lx = gx - ((q & 1) ? p.xoff1 : 0);
                const int ly = gy - ((q >> 1) ? p.yoff1 : 0);
                if (lx < 0 || ly < 0 || lx >= NTAPS || ly >= NTAPS)
                    continue;
                const int idx = q * NTAPS * NTAPS + ly * NTAPS + lx;
                const float wgt = wp[idx];
                acc[q] = fma(float2(wgt), c, acc[q]);
                if (ANTIRING && arp[idx] != 0.0f) {
                    float2 wl = wgt * pow32(cc_lo + 0.1f);
                    float2 wh = wgt * pow32(cc_hi + 0.1f);
                    ar_lo[q] += wl * cc_lo;
                    ws_lo[q] += wl;
                    ar_hi[q] += wh * cc_hi;
                    ws_hi[q] += wh;
                }
            }
        }
    }

    for (int q = 0; q < 4; q++) {
        if (ANTIRING) {
            /* libplacebo: a soft minimum and maximum of the nearest samples,
             * clamp to them, and take their midpoint where they cross. */
            float2 lo = (1.0f - ar_lo[q] / ws_lo[q]) / p.norm;
            float2 hi = (ar_hi[q] / ws_hi[q]) / p.norm;
            float2 v = clamp(acc[q], lo, hi);
            v = select(v, 0.5f * (lo + hi), lo > hi);
            acc[q] = mix(acc[q], v, p.antiring);
        }
        out[q] = acc[q];
    }
}

kernel void chroma_upsample(src_tex   src_y  [[texture(0)]],
                            src_tex   src_c0 [[texture(1)]],
                            src_tex   src_c1 [[texture(2), function_constant(PLANAR)]],
                            dst_tex   dst_y  [[texture(3)]],
                            dst_tex   dst_c  [[texture(4)]],
                            constant ChromaParams& p [[buffer(0)]],
                            constant float* w        [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.csize.x || gid.y >= p.csize.y)
        return;

    ChromaLoader load;
    load.c0 = src_c0;
    if (PLANAR)
        load.c1 = src_c1;
    else
        load.c1 = src_c0;
    load.last = int2(p.csize) - 1;
    load.scale = p.in_scale;
    load.unshift = p.in_unshift;

    float2 out[4];
    if (POLAR)
        chroma_quad_polar(load, int(gid.x), int(gid.y), p, w, out);
    else
        chroma_quad_ortho(load, int(gid.x), int(gid.y), p, w, out);

    for (uint q = 0; q < 4; q++) {
        const uint2 pos = uint2(gid.x * 2 + (q & 1), gid.y * 2 + (q >> 1));
        if (pos.x >= p.lsize.x || pos.y >= p.lsize.y)
            continue;
        float2 code = clamp(rint(out[q] * p.depth_mul), 0.0f, p.out_max);
        dst_c.write(float4(code * p.out_mul, 0.0f, 0.0f), pos);

        float y = floor(rint(src_y.read(pos).x * p.in_scale) * p.in_unshift);
        dst_y.write(float4(rint(y * p.depth_mul) * p.out_mul, 0.0f, 0.0f, 0.0f), pos);
    }
}

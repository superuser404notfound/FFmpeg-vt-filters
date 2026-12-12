/*
 * Dither for VideoToolbox frames, as a Metal compute kernel.
 *
 * A port of libplacebo's pl_shader_dither (src/shaders/dithering.c, by Niklas
 * Haas and the libplacebo contributors, LGPL-2.1-or-later, read at libplacebo
 * commit cb1ad12c): the four dither methods (blue noise, ordered LUT, fixed
 * ordered, white noise), its temporal mode (the matrix rotated and mirrored
 * over an 8-frame cycle) and its rounding rule,
 * color = floor(color * steps + bias) / steps. The white noise is libplacebo's
 * pcg3d PRNG (Mark Jarzynski and Marc Olano, "Hash Functions for GPU
 * Rendering", JCGT 2020).
 *
 * The texture plumbing follows libavfilter/metal/vf_yadif_videotoolbox.metal:
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *               2020 Stefan Dyulgerov <stefan.dyulgerov@gmail.com>
 *
 * Copyright (c) 2026 Michael Connelly
 *
 * Changes from libplacebo: the math is done on integer code values with
 * 32-bit integers, so the output is exact and a CPU reference can reproduce
 * every sample. The noise matrices are uploaded by the filter as integer
 * ranks. Limited range output is dithered on a shifted grid (one step is one
 * code of the target depth); full range on a scaled grid (0 and white map to
 * 0 and white), which is libplacebo's "dither onto the sample grid" rule. No
 * gamma correction: libplacebo applies it only to targets of 4 bits or less.
 *
 * Every method but white noise reads its bias from a matrix: blue noise,
 * ordered, ordered_fixed (libplacebo's bit math, evaluated by the filter into
 * a 16x16 table) and none (a 1x1 matrix holding 1/2). The temporal mode's
 * symmetry and the quantizer's shifts are worked out by the filter once per
 * frame and come in the parameters.
 *
 * Structure, for fusing into other kernels: everything a kernel needs to
 * dither one sample is in the "stage functions" below (dither_matrix_bias,
 * dither_pcg3d, dither_quantize_limited, dither_quantize_full). The kernels at
 * the end only read, call them and write. A kernel that ends with a 4:2:0
 * write can call the same functions in place of its rounding and produce the
 * same samples.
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
#include <metal_integer>
#include <metal_texture>

using namespace metal;

/*
 * Must match struct mtlDitherParams in vf_dither_videotoolbox.m. Everything
 * that is the same for every sample of a frame is computed there.
 *
 * in_shift:   how far the input sample sits above bit 0 in its container (6 for p010).
 * out_shift:  how far the output code is shifted up in its container: the
 *             format's own shift plus any depth the target leaves unused.
 * out_max:    the largest output code, 2^out_depth - 1.
 * frame:      frame index for white noise (0 when static).
 * k, r_shift, b_shift, up_shift: the limited range quantizer, see below.
 * in_depth, in_max: the full range quantizer: input depth D and 2^D - 1.
 * bias_bits:  the bias is B / 2^bias_bits, B an integer below 2^bias_bits.
 * lut_mask:   matrix size - 1.
 * lut_xor, lut_shift: the matrix entry of a sample, see dither_matrix_bias.
 */
struct ditherParams {
    uint  in_shift;
    uint  out_shift;
    uint  out_max;
    uint  frame;
    uint  k;
    uint  r_shift;
    uint  b_shift;
    uint  up_shift;
    uint  in_depth;
    uint  in_max;
    uint  bias_bits;
    uint  lut_mask;
    uint2 lut_xor;
    uint2 lut_shift;
};

/* ------------------------------------------------------------------------
 * Stage functions
 * --------------------------------------------------------------------- */

/*
 * The matrix entry for the sample at pos (in the plane's own pixels). Each
 * axis of pos, wrapped to the matrix, is flipped by lut_xor and moved to the
 * column (shift 0) or the row (shift log2 size) of the index. That covers the
 * eight symmetries of libplacebo's temporal mode (vf_dither_videotoolbox.m
 * derives them) without a branch: a switch over the phase made the kernel
 * about 20% slower even with the phase fixed (M1 Max, 1080).
 */
static inline uint dither_matrix_bias(uint2 pos, device const ushort *lut, constant ditherParams &p)
{
    const uint2 c = ((pos & p.lut_mask) ^ p.lut_xor) << p.lut_shift;
    return uint(lut[c.x | c.y]);
}

/* libplacebo's sh_prng: pcg3d, the top 24 bits of the first lane. */
static inline uint dither_pcg3d(uint3 s)
{
    s = 1664525u * s + uint3(1013904223u);
    s.x += s.y * s.z;
    s.y += s.z * s.x;
    s.z += s.x * s.y;
    s ^= s >> 16u;
    s.x += s.y * s.z;
    s.y += s.z * s.x;
    s.z += s.x * s.y;
    return s.x >> 8u;
}

/* a * b >= c * d for 32-bit operands, compared as 64-bit products. */
static inline bool dither_mul_ge(uint a, uint b, uint c, uint d)
{
    const uint hi_ab = mulhi(a, b), hi_cd = mulhi(c, d);
    return hi_ab != hi_cd ? hi_ab > hi_cd : a * b >= c * d;
}

/*
 * One integer code n (in_depth bits) to the target depth, with bias
 * B / 2^b in [0, 1), b = bias_bits: floor(n * steps_out / steps_in + bias).
 * Split into a whole part q and a remainder r, so every product fits in 32
 * bits (or is compared as 64 bits): the result is q, plus 1 if the remainder
 * and the bias reach the next step.
 *
 * Shifted grid (limited range): n / 2^k, k = in_depth - out_depth. On the
 * common denominator 2^m, m = max(b, k), the test r / 2^k + B / 2^b >= 1 is
 * (r << (m - k)) + (B << (m - b)) >= 2^m. Both terms are below 2^m (m <= 24),
 * so the sum shifted down by m is the 0 or 1 to add.
 */
static inline uint dither_quantize_limited(uint n, uint bias, constant ditherParams &p)
{
    const uint r  = n & ((1u << p.k) - 1u);
    const uint up = ((r << p.r_shift) + (bias << p.b_shift)) >> p.up_shift;
    return min((n >> p.k) + up, p.out_max);
}

/*
 * Scaled grid (full range): n * out_max / in_max, in_max = 2^D - 1. The
 * product t is below 2^(2D), where t / (2^D - 1) = (t + (t >> D) + 1) >> D;
 * checked for every t this can see, D 1 to 16. An integer division made the
 * full range kernel about 2.4 times slower than limited range.
 */
static inline uint dither_quantize_full(uint n, uint bias, constant ditherParams &p)
{
    const uint b = p.bias_bits;
    const uint t = n * p.out_max;              /* < 2^32: both factors below 2^16 */
    const uint q = (t + (t >> p.in_depth) + 1u) >> p.in_depth;
    const uint r = t - q * p.in_max;
    /* r / in_max + B / 2^b >= 1  <=>  r * 2^b >= (2^b - B) * in_max */
    const bool up = dither_mul_ge(r, 1u << b, (1u << b) - bias, p.in_max);
    return min(q + (up ? 1u : 0u), p.out_max);
}

/* ------------------------------------------------------------------------
 * Kernels
 *
 * One entry point per method kind (matrix or white noise) and range: a
 * runtime choice between them cost 7 to 35% (M1 Max, 1080), the full range
 * quantizer holding registers the limited one then cannot use.
 * --------------------------------------------------------------------- */

typedef texture2d<uint, access::read>  rtex;
typedef texture2d<uint, access::write> wtex;

template <bool WHITE>
static inline uint dither_bias(uint2 pos, device const ushort *lut, constant ditherParams &p)
{
    return WHITE ? dither_pcg3d(uint3(pos.x, pos.y, p.frame)) : dither_matrix_bias(pos, lut, p);
}

template <bool FULL>
static inline uint dither_quantize(uint n, uint bias, constant ditherParams &p)
{
    return FULL ? dither_quantize_full(n, bias, p) : dither_quantize_limited(n, bias, p);
}

/*
 * One texel of CHANNELS samples. Both channels of a texel get the same bias,
 * as in libplacebo, which dithers a plane's components with one bias value
 * per pixel. A one-channel texel quantizes only .x.
 */
template <bool FULL, uint CHANNELS>
static inline void dither_texel(wtex dst, rtex src, uint2 pos, uint bias, constant ditherParams &p)
{
    const uint2 v = src.read(pos).xy >> p.in_shift;
    if (CHANNELS == 1)
        dst.write(uint4(dither_quantize<FULL>(v.x, bias, p) << p.out_shift, 0u, 0u, 0u), pos);
    else
        dst.write(uint4(uint2(dither_quantize<FULL>(v.x, bias, p),
                              dither_quantize<FULL>(v.y, bias, p)) << p.out_shift, 0u, 0u), pos);
}

/* One plane per dispatch, CHANNELS per texel (any planar layout). */
template <bool WHITE, bool FULL, uint CHANNELS>
static inline void dither_plane(wtex dst, rtex src, device const ushort *lut,
                                constant ditherParams &p, uint2 pos)
{
    if (pos.x >= dst.get_width() || pos.y >= dst.get_height())
        return;
    dither_texel<FULL, CHANNELS>(dst, src, pos, dither_bias<WHITE>(pos, lut, p), p);
}

/*
 * Both planes of a semi-planar frame (NV12, P010, NV16, P210, P216, NV24,
 * P410, P416) in one dispatch over the luma size. The chroma texel at (x, y)
 * gets the bias of chroma position (x, y), which is the bias of the luma
 * sample at (x, y), so the luma thread there does both and works the bias out
 * once. Same samples as dither_plane on each plane.
 */
template <bool WHITE, bool FULL>
static inline void dither_joint(wtex dst_y, wtex dst_c, rtex src_y, rtex src_c,
                                device const ushort *lut, constant ditherParams &p, uint2 pos)
{
    if (pos.x >= dst_y.get_width() || pos.y >= dst_y.get_height())
        return;
    const uint bias = dither_bias<WHITE>(pos, lut, p);
    dither_texel<FULL, 1>(dst_y, src_y, pos, bias, p);
    if (pos.x < dst_c.get_width() && pos.y < dst_c.get_height())
        dither_texel<FULL, 2>(dst_c, src_c, pos, bias, p);
}

#define DITHER_PLANE(name, white, full, channels)                                              \
kernel void name(wtex dst [[texture(0)]], rtex src [[texture(1)]],                             \
                 device const ushort *lut [[buffer(0)]], constant ditherParams &p [[buffer(1)]], \
                 uint2 pos [[thread_position_in_grid]])                                        \
{                                                                                              \
    dither_plane<white, full, channels>(dst, src, lut, p, pos);                                \
}

#define DITHER_JOINT(name, white, full)                                                        \
kernel void name(wtex dst_y [[texture(0)]], wtex dst_c [[texture(1)]],                         \
                 rtex src_y [[texture(2)]], rtex src_c [[texture(3)]],                         \
                 device const ushort *lut [[buffer(0)]], constant ditherParams &p [[buffer(1)]], \
                 uint2 pos [[thread_position_in_grid]])                                        \
{                                                                                              \
    dither_joint<white, full>(dst_y, dst_c, src_y, src_c, lut, p, pos);                        \
}

DITHER_PLANE(dither_plane1_matrix,      false, false, 1)
DITHER_PLANE(dither_plane1_matrix_full, false, true,  1)
DITHER_PLANE(dither_plane1_white,       true,  false, 1)
DITHER_PLANE(dither_plane1_white_full,  true,  true,  1)
DITHER_PLANE(dither_plane2_matrix,      false, false, 2)
DITHER_PLANE(dither_plane2_matrix_full, false, true,  2)
DITHER_PLANE(dither_plane2_white,       true,  false, 2)
DITHER_PLANE(dither_plane2_white_full,  true,  true,  2)
DITHER_JOINT(dither_joint_matrix,       false, false)
DITHER_JOINT(dither_joint_matrix_full,  false, true)
DITHER_JOINT(dither_joint_white,        true,  false)
DITHER_JOINT(dither_joint_white_full,   true,  true)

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
 * Structure, for fusing into other kernels: everything a kernel needs to
 * dither one sample is in the "stage functions" below (dither_bias,
 * dither_quantize). The two kernels at the end only
 * read, call them and write. A kernel that ends with a 4:2:0 write can call
 * the same functions in place of its rounding and produce the same samples.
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

/* Must match enum DitherMethod in vf_dither_videotoolbox.m. */
#define DITHER_NONE          0u /* round to nearest (libplacebo with dithering off) */
#define DITHER_BLUE_NOISE    1u
#define DITHER_ORDERED_LUT   2u
#define DITHER_ORDERED_FIXED 3u
#define DITHER_WHITE_NOISE   4u

/*
 * Must match struct mtlDitherParams in vf_dither_videotoolbox.m.
 *
 * in_shift:   how far the input sample sits above bit 0 in its container (6 for p010).
 * in_depth:   input depth in bits, 1 to 16.
 * out_depth:  target depth in bits, 1 to in_depth.
 * out_shift:  how far the output code is shifted up in its container: the
 *             format's own shift plus any depth the target leaves unused.
 * full_range: 1 for a scaled grid (full range), 0 for a shifted grid.
 * method:     DITHER_*.
 * lut_sizeb:  log2 of the matrix size (LUT methods; 4 for ordered_fixed).
 * bias_bits:  the bias is B / 2^bias_bits, B an integer below 2^bias_bits.
 * phase:      temporal phase, 0 to 7 (0 when static).
 * frame:      frame index for white noise (0 when static).
 * sub_x/y:    log2 chroma subsampling, for the joint kernel.
 */
struct ditherParams {
    uint in_shift;
    uint in_depth;
    uint out_depth;
    uint out_shift;
    uint full_range;
    uint method;
    uint lut_sizeb;
    uint bias_bits;
    uint phase;
    uint frame;
    uint sub_x;
    uint sub_y;
};

/* ------------------------------------------------------------------------
 * Stage functions
 * --------------------------------------------------------------------- */

/*
 * libplacebo's temporal transform. It maps pos = fract((xy + 0.5) / size)
 * through fract(rot * pos + 1), rot the column-major matrix
 * {{cos r, -sin r}, {m sin r, m cos r}}, r = phase * pi / 2, m = phase < 4 ? 1 : -1.
 * On matrix indices that is one of the eight symmetries of the square:
 */
static inline uint2 dither_coord(uint2 pos, uint sizeb, uint phase)
{
    const uint m = (1u << sizeb) - 1u;
    const uint x = pos.x & m, y = pos.y & m;
    switch (phase & 7u) {
    case 0u: return uint2(x,     y    );
    case 1u: return uint2(y,     m - x);
    case 2u: return uint2(m - x, m - y);
    case 3u: return uint2(m - y, x    );
    case 4u: return uint2(x,     m - y);
    case 5u: return uint2(m - y, m - x);
    case 6u: return uint2(m - x, y    );
    default: return uint2(y,     x    );
    }
}

/* libplacebo's PL_DITHER_ORDERED_FIXED: a 16x16 Bayer matrix from bit math. */
static inline uint dither_ordered_fixed(uint2 xy)
{
    xy.x = xy.x ^ xy.y;
    xy = (xy | xy << 2) & uint2(0x33333333u);
    xy = (xy | xy << 1) & uint2(0x55555555u);
    uint b = xy.x + (xy.y << 1);
    b = ((b * 0x0802u) & 0x22110u) | ((b * 0x8020u) & 0x88440u);
    b = 0x10101u * b;
    return (b >> 16) & 0xFFu;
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

/*
 * The bias for the sample at pos (in the plane's own pixels), as the integer
 * B of B / 2^bias_bits. lut holds the matrix as ranks (DITHER_BLUE_NOISE,
 * DITHER_ORDERED_LUT); other methods do not read it.
 */
static inline uint dither_bias(uint2 pos, device const ushort *lut, constant ditherParams &p)
{
    switch (p.method) {
    case DITHER_BLUE_NOISE:
    case DITHER_ORDERED_LUT: {
        const uint2 c = dither_coord(pos, p.lut_sizeb, p.phase);
        return uint(lut[(c.y << p.lut_sizeb) | c.x]);
    }
    case DITHER_ORDERED_FIXED:
        return dither_ordered_fixed(dither_coord(pos, 4u, p.phase));
    case DITHER_WHITE_NOISE:
        return dither_pcg3d(uint3(pos.x, pos.y, p.frame));
    default:
        return 1u; /* 1 / 2: round to nearest */
    }
}

/* a * b >= c * d for 32-bit operands, compared as 64-bit products. */
static inline bool dither_mul_ge(uint a, uint b, uint c, uint d)
{
    const uint hi_ab = mulhi(a, b), hi_cd = mulhi(c, d);
    return hi_ab != hi_cd ? hi_ab > hi_cd : a * b >= c * d;
}

/*
 * One integer code n (in_depth bits) to the target depth, with bias
 * B / 2^bias_bits in [0, 1): floor(n * steps_out / steps_in + bias).
 *
 *   shifted grid: n / 2^(in_depth - out_depth)
 *   scaled grid:  n * (2^out_depth - 1) / (2^in_depth - 1)
 *
 * Split into a whole part q and a remainder, so every product fits in 32 bits
 * (or is compared as 64 bits): the result is q, plus 1 if remainder + bias
 * reaches the next step.
 */
static inline uint dither_quantize(uint n, uint bias, constant ditherParams &p)
{
    const uint b = p.bias_bits;
    const uint out_max = (1u << p.out_depth) - 1u;
    uint q, up;

    if (p.full_range) {
        const uint in_max = (1u << p.in_depth) - 1u;
        const uint t = n * out_max;            /* < 2^32: both factors below 2^16 */
        const uint r = t % in_max;
        q = t / in_max;
        /* r / in_max + B / 2^b >= 1  <=>  r * 2^b >= (2^b - B) * in_max */
        up = dither_mul_ge(r, 1u << b, (1u << b) - bias, in_max);
    } else {
        const uint k = p.in_depth - p.out_depth;
        const uint r = n & ((1u << k) - 1u);
        q = n >> k;
        /* r / 2^k + B / 2^b >= 1 */
        up = b >= k ? (r << (b - k)) + bias >= (1u << b)
                    : r + (bias << (k - b)) >= (1u << k);
    }
    return min(q + (up ? 1u : 0u), out_max);
}

/* ------------------------------------------------------------------------
 * Kernels
 * --------------------------------------------------------------------- */

typedef texture2d<uint, access::read>  rtex;
typedef texture2d<uint, access::write> wtex;

static inline uint2 dither_texel(uint2 v, uint2 pos, device const ushort *lut,
                                 constant ditherParams &p)
{
    const uint bias = dither_bias(pos, lut, p);
    /* Both channels of a texel get the same bias, as in libplacebo, which
     * dithers a plane's components with one bias value per pixel. */
    return uint2(dither_quantize(v.x >> p.in_shift, bias, p),
                 dither_quantize(v.y >> p.in_shift, bias, p)) << p.out_shift;
}

/* One plane per dispatch, 1 or 2 channels per texel (any planar layout). */
kernel void dither_plane(
    wtex dst [[texture(0)]],
    rtex src [[texture(1)]],
    device const ushort *lut [[buffer(0)]],
    constant ditherParams &p [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= dst.get_width() || pos.y >= dst.get_height())
        return;
    dst.write(uint4(dither_texel(src.read(pos).xy, pos, lut, p), 0u, 0u), pos);
}

/*
 * Both planes of a semi-planar frame (NV12, P010, NV16, P210, P216, NV24,
 * P410, P416) in one dispatch: one thread per chroma texel, which also does
 * the 1, 2 or 4 luma samples above it. Same samples as dither_plane on each
 * plane, one dispatch instead of two.
 */
kernel void dither_joint(
    wtex dst_y [[texture(0)]],
    wtex dst_c [[texture(1)]],
    rtex src_y [[texture(2)]],
    rtex src_c [[texture(3)]],
    device const ushort *lut [[buffer(0)]],
    constant ditherParams &p [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= dst_c.get_width() || pos.y >= dst_c.get_height())
        return;

    dst_c.write(uint4(dither_texel(src_c.read(pos).xy, pos, lut, p), 0u, 0u), pos);

    const uint lw = dst_y.get_width(), lh = dst_y.get_height();
    const uint bw = 1u << p.sub_x, bh = 1u << p.sub_y;
    for (uint dy = 0; dy < bh; dy++) {
        for (uint dx = 0; dx < bw; dx++) {
            const uint2 l = uint2((pos.x << p.sub_x) + dx, (pos.y << p.sub_y) + dy);
            if (l.x < lw && l.y < lh)
                dst_y.write(uint4(dither_texel(src_y.read(l).xy, l, lut, p), 0u, 0u), l);
        }
    }
}

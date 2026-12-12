/*
 * Debanding for VideoToolbox frames, as a Metal compute kernel.
 *
 * A port of pl_shader_deband() from libplacebo (src/shaders/sampling.c) and
 * of the pcg3d sh_prng() it uses (src/shaders.c), by Niklas Haas and the
 * libplacebo contributors, LGPL-2.1-or-later, read at libplacebo commit
 * cb1ad12c. pcg3d is from Mark Jarzynski and Marc Olano, "Hash Functions for
 * GPU Rendering", JCGT 9(3), 2020.
 *
 * The texture plumbing follows libavfilter/metal/vf_yadif_videotoolbox.metal:
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *               2020 Stefan Dyulgerov <stefan.dyulgerov@gmail.com>
 *
 * Copyright (c) 2026 Michael Connelly
 *
 * Changes from the GLSL: ported to the Metal Shading Language; works on the
 * integer sample values of each plane (code values) instead of normalized
 * floats, with the threshold, grain and neutral values converted to code
 * units on the CPU; reads and writes the planes as integer textures; reads
 * texels by integer coordinate with the clamp-to-edge, nearest-neighbour rule
 * libplacebo's sampler applies; can write a deeper output format than its
 * input; can do both planes of a two-plane frame in one dispatch.
 *
 * Per sample and iteration i (1-based), as in libplacebo:
 *   r      = prng(state)                         state = (x, y, frame)
 *   d      = r.x * i * radius at angle r.y * 2 pi
 *   avg    = mean of the samples at (+dx,+dy) (-dx,+dy) (-dx,-dy) (+dx,-dy)
 *   res    = avg if |res - avg| <= threshold / i, else res
 * then, if grain > 0:
 *   res   += min(|res - neutral|, grain) * (prng(state) - 0.5)
 *
 * Exactness: the samples are integers held in floats. Four of them sum to
 * less than 2^18 at 16 bits, far below the 2^24 a float holds exactly, so the
 * average is exact at every depth up to 16 bits and is a multiple of 0.25 of
 * an input code. With no grain, an 8-bit input written to a 10-bit output
 * (code << 2) therefore loses nothing.
 *
 * The angle uses fast::cos and fast::sin, as GLSL's cos and sin are on most
 * GPUs. Against a C reference using libm, about one sample in two million
 * picks a different texel, each one a sampling position within 1e-3 of a texel
 * edge; precise:: trig halves that and costs about a quarter more GPU time.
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

using namespace metal;

/* Specialized when the pipeline is built, so the loop is unrolled and unused
 * paths are compiled out. kShift is how far the input sample sits above bit
 * 0 (6 for P010, else 0); as a constant, the shift of every gathered sample
 * disappears where it is 0. */
constant int  kIterations [[function_constant(0)]];
constant bool kGrain      [[function_constant(1)]];
constant uint kShift      [[function_constant(2)]];

/*
 * Per-plane parameters. Must match struct mtlDebandParams in
 * vf_debanditer_videotoolbox.m.
 *
 * out_shift:            how far the output sample sits above bit 0, in bits.
 * out_mul:              output code per input code (2^(out-in) for limited
 *                       range, (2^out-1)/(2^in-1) for full range).
 * out_max:              the largest output code.
 * threshold, grain:     libplacebo's values converted to input codes.
 * radius:               in samples of this plane, as in libplacebo.
 * neutral:              grain_neutral per channel, in input codes.
 * sub_x, sub_y:         luma samples per chroma sample (fused kernel only,
 *                       read from the chroma plane's parameters).
 * frame:                the PRNG's third seed word (0 when not temporal).
 */
struct debandParams {
    uint   width;
    uint   height;
    uint   out_shift;
    float  out_mul;
    float  out_max;
    float  threshold;
    float  radius;
    float  grain;
    float2 neutral;
    uint   sub_x;
    uint   sub_y;
    uint   frame;
    uint   pad1;
};

/* The planes are bound as R8Uint, RG8Uint, R16Uint or RG16Uint textures, so
 * texels are read and written as container integers: no unorm conversion,
 * and no rounding back to an integer. */
typedef texture2d<uint, access::read>  src_tex;
typedef texture2d<uint, access::write> dst_tex;

/* The lanes of a plane: float for a one-channel plane (luma, or any plane of
 * a three-plane format), float2 for a two-channel one (CbCr). With one lane
 * the compiler drops the second lane's unpacking and arithmetic. */
static inline float  lanes(float2 v, float)  { return v.x; }
static inline float2 lanes(float2 v, float2) { return v; }

static inline uint4 texel(float v, uint shift)  { return uint4(uint(v) << shift); }
static inline uint4 texel(float2 v, uint shift) { return (uint2(v) << shift).xyyy; }

/* One texel as integer samples. */
template <typename V>
static inline V load(src_tex tex, uint2 pos)
{
    return lanes(float2(tex.read(pos).xy >> kShift), V());
}

/*
 * One texel's samples as integers, for the average. libplacebo samples at
 * pos + pt * (dx, dy) with a nearest-neighbour, clamp-to-edge sampler; in
 * texel units that is clamp(floor(x + 0.5 + dx), 0, width - 1). Clamping the
 * position to [0, width - 0.5] first and then truncating gives the same
 * texel for every finite position: below 0 both give 0, from width - 1 up
 * both give width - 1, and in between truncation is floor. width - 0.5 is
 * exact in a float for any texture size.
 */
static inline uint2 fetch(src_tex tex, uint2 pos, float dx, float dy,
                          constant debandParams& p)
{
    float2 f = float2(pos) + 0.5f + float2(dx, dy);
    f = clamp(f, float2(0.0f), float2(p.width, p.height) - 0.5f);
    return tex.read(uint2(f)).xy >> kShift;
}

/* sh_prng(): pcg3d, the result made from the 24 high bits of each word. */
static inline float3 prng(thread uint3& s)
{
    s = 1664525u * s + uint3(1013904223u);
    s.x += s.y * s.z;
    s.y += s.z * s.x;
    s.z += s.x * s.y;
    s ^= s >> 16u;
    s.x += s.y * s.z;
    s.y += s.z * s.x;
    s.z += s.x * s.y;
    return float3(s >> 8u) * (1.0f / 16777216.0f);
}

template <typename V>
static inline void deband_texel(dst_tex dst, src_tex src, uint2 pos,
                                constant debandParams& p)
{
    uint3 state = uint3(pos.x, pos.y, p.frame);
    V res = load<V>(src, pos);

    for (int i = 1; i <= kIterations; i++) {
        // A random angle and distance. libplacebo prints 2 pi with %f.
        float2 d = prng(state).xy * float2(float(i) * p.radius, 6.283185f);
        d = d.x * float2(fast::cos(d.y), fast::sin(d.y));

        // Samples at quarter-turn intervals around the source sample,
        // summed as integers (below 2^18, so the float is exact) and
        // converted once.
        uint2 sum = fetch(src, pos, +d.x, +d.y, p);
        sum += fetch(src, pos, -d.x, +d.y, p);
        sum += fetch(src, pos, -d.x, -d.y, p);
        sum += fetch(src, pos, +d.x, -d.y, p);
        V avg = lanes(float2(sum), V()) * 0.25f;

        V diff  = abs(res - avg);
        V bound = V(p.threshold / float(i));
        res = select(avg, res, diff > bound);
    }

    if (kGrain) {
        // Less grain near the neutral value (black for luma, grey for chroma).
        V strength = min(abs(res - lanes(p.neutral, V())), V(p.grain));
        res += strength * (lanes(prng(state).xy, V()) - V(0.5f));
    }

    V out = clamp(rint(res * p.out_mul), V(0.0f), V(p.out_max));
    dst.write(texel(out, p.out_shift), pos);
}

/* One plane per dispatch: a one-channel plane. */
kernel void deband_r(dst_tex dst [[texture(0)]],
                     src_tex src [[texture(1)]],
                     constant debandParams& p [[buffer(0)]],
                     uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;
    deband_texel<float>(dst, src, pos, p);
}

/* One plane per dispatch: a two-channel plane. */
kernel void deband_rg(dst_tex dst [[texture(0)]],
                      src_tex src [[texture(1)]],
                      constant debandParams& p [[buffer(0)]],
                      uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;
    deband_texel<float2>(dst, src, pos, p);
}

/*
 * Both planes of a two-plane frame (NV12, P010, NV16, ...) in one dispatch:
 * one thread per chroma texel, which also does the sub_x * sub_y luma samples
 * it covers. Each sample keeps its own plane coordinates as PRNG seed, so the
 * output equals that of a deband_r and a deband_rg dispatch.
 */
kernel void deband_fused(dst_tex dst0 [[texture(0)]],
                         src_tex src0 [[texture(1)]],
                         dst_tex dst1 [[texture(2)]],
                         src_tex src1 [[texture(3)]],
                         constant debandParams& p0 [[buffer(0)]],
                         constant debandParams& p1 [[buffer(1)]],
                         uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= p1.width || pos.y >= p1.height)
        return;

    for (uint j = 0; j < p1.sub_y; j++) {
        for (uint i = 0; i < p1.sub_x; i++) {
            uint2 lpos = uint2(pos.x * p1.sub_x + i, pos.y * p1.sub_y + j);
            if (lpos.x < p0.width && lpos.y < p0.height)
                deband_texel<float>(dst0, src0, lpos, p0);
        }
    }
    deband_texel<float2>(dst1, src1, pos, p1);
}

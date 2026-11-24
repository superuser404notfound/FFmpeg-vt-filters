/*
 * BWDIF for VideoToolbox frames, as a Metal compute kernel.
 *
 * The arithmetic and coefficients are those of libavfilter/bwdifdsp.c:
 * Copyright (C) 2016 Thomas Mundt <loudmax@yahoo.de>
 *
 * Based on YADIF (Yet Another Deinterlacing Filter)
 * Copyright (C) 2006-2011 Michael Niedermayer <michaelni@gmx.at>
 *               2010      James Darnley <james.darnley@gmail.com>
 *
 * With use of Weston 3 Field Deinterlacing Filter algorithm
 * Copyright (C) 2012 British Broadcasting Corporation, All Rights Reserved
 * Author of de-interlace algorithm: Jim Easterbrook for BBC R&D
 * Based on the process described by Martin Weston for BBC R&D
 *
 * The texture plumbing follows libavfilter/metal/vf_yadif_videotoolbox.metal:
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *               2020 Stefan Dyulgerov <stefan.dyulgerov@gmail.com>
 *
 * The arithmetic is the integer arithmetic of bwdifdsp.c, done on the sample
 * values the CPU filter sees, so the output matches the CPU bwdif filter bit
 * for bit, edge rows and the boundary fields included.
 *
 * The integer values are held in floats, which GPUs run faster than 32-bit
 * integer math. A float holds every integer up to 2^24 exactly; for samples of
 * up to 10 bits every sum and product here stays below that (the largest is
 * about 15.6 million, in the high-frequency term), and each right shift
 * x >> n is floor(x * 2^-n), which matches C's >> on negative values too.
 * Deeper samples would overflow that range, so the filter refuses them.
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
 * Parameters for the deint kernel. Must match struct mtlBwdifParams in
 * vf_bwdif_videotoolbox.m.
 *
 * parity:    the field kept as is (rows with y % 2 == parity are copied).
 * tff:       top field first.
 * field_end: set when the yadif_common.c scheduler selects YADIF_FIELD_END.
 *            Such a field is interpolated spatially only, as in vf_bwdif.c.
 * shift:     how far the sample sits above bit 0 in its container (6 for p010).
 * scale:     the largest container value (255 or 65535), to read unorm texels
 *            back as integers.
 * clip_max:  the largest sample value, (1 << depth) - 1.
 */
struct deintParams {
    uint parity;
    uint tff;
    uint field_end;
    uint shift;
    uint scale;
    int clip_max;
};

/* coef_lf and coef_hf are from BBC PH-2071 (Weston 3 field deinterlacer).
 * coef_sp is tuned to match their perceived sharpness on spatial-only
 * interpolation. Same values as bwdifdsp.c. */
constant float coef_lf[2] = { 4309.0f, 213.0f };
constant float coef_hf[3] = { 5570.0f, 3801.0f, 1016.0f };
constant float coef_sp[2] = { 5077.0f, 981.0f };

typedef texture2d<float, access::read> src_tex;

/* One texel as integer samples; .y is 0 on a single-channel plane. The shift
 * is done on integers, a runtime reciprocal may be off by one ulp. */
static inline float2 load(src_tex tex, uint x, int y, constant deintParams& p)
{
    float2 v = tex.read(uint2(x, uint(y))).xy;
    return float2(uint2(rint(v * float(p.scale))) >> p.shift);
}

static inline float2 store_value(float2 v, constant deintParams& p)
{
    return v * float(1u << p.shift) / float(p.scale);
}

static inline float2 bw_max3(float2 a, float2 b, float2 c) { return max(a, max(b, c)); }
static inline float2 bw_min3(float2 a, float2 b, float2 c) { return min(a, min(b, c)); }

kernel void deint(
    texture2d<float, access::write> dst [[texture(0)]],
    src_tex prev [[texture(1)]],
    src_tex cur  [[texture(2)]],
    src_tex next [[texture(3)]],
    constant deintParams& p [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]])
{
    const int w = int(dst.get_width());
    const int h = int(dst.get_height());
    const uint x = pos.x;
    const int y = int(pos.y);

    if (int(x) >= w || y >= h)
        return;

    // The kept field passes through unchanged.
    if (uint(y) % 2 == p.parity) {
        dst.write(cur.read(pos), pos);
        return;
    }

    const float2 zero = float2(0.0f);
    const float2 cmax = float2(float(p.clip_max));

    // Neighbouring rows, mirrored at the frame edges exactly as vf_bwdif.c does.
    const int yp1 = (y + 1) < h ? y + 1 : y - 1;
    const int ym1 = y > 0 ? y - 1 : y + 1;

    if (p.field_end) {
        const int yp3 = (y + 3) < h ? y + 3 : y - 1;
        const int ym3 = y > 2 ? y - 3 : y + 1;
        float2 interpol = floor((coef_sp[0] * (load(cur, x, ym1, p) + load(cur, x, yp1, p))
                       - coef_sp[1] * (load(cur, x, ym3, p) + load(cur, x, yp3, p))) * (1.0f / 8192.0f));
        dst.write(store_value(clamp(interpol, zero, cmax), p).xyyy, pos);
        return;
    }

    // In bwdifdsp.c's names, prev2 / next2 are the frames holding this row's
    // field, before and after, and prev / next are the frames either side of cur.
    const bool prev2_is_prev = (p.parity ^ p.tff) != 0;
    src_tex prev2 = prev2_is_prev ? prev : cur;
    src_tex next2 = prev2_is_prev ? cur  : next;

    const float2 c = load(cur, x, ym1, p);
    const float2 e = load(cur, x, yp1, p);
    const float2 p2_0 = load(prev2, x, y, p);
    const float2 n2_0 = load(next2, x, y, p);
    const float2 d = floor((p2_0 + n2_0) * 0.5f);

    const float2 temporal_diff0 = abs(p2_0 - n2_0);
    const float2 temporal_diff1 = floor((abs(load(prev, x, ym1, p) - c) + abs(load(prev, x, yp1, p) - e)) * 0.5f);
    const float2 temporal_diff2 = floor((abs(load(next, x, ym1, p) - c) + abs(load(next, x, yp1, p) - e)) * 0.5f);
    float2 diff = bw_max3(floor(temporal_diff0 * 0.5f), temporal_diff1, temporal_diff2);
    // bwdifdsp.c returns the temporal average before the spatial check when
    // nothing moved, so this test uses diff as it stands here.
    const bool2 still = diff == float2(0.0f);

    const bool edge = (y < 4) || ((y + 5) > h);
    // filter_edge runs the spatial check only away from the outermost rows.
    const bool spat = !edge || !((y < 2) || ((y + 3) > h));

    float2 interpol;
    if (spat) {
        const float2 p2_m2 = load(prev2, x, y - 2, p);
        const float2 n2_m2 = load(next2, x, y - 2, p);
        const float2 p2_p2 = load(prev2, x, y + 2, p);
        const float2 n2_p2 = load(next2, x, y + 2, p);
        const float2 b = floor((p2_m2 + n2_m2) * 0.5f) - c;
        const float2 f = floor((p2_p2 + n2_p2) * 0.5f) - e;
        const float2 dc = d - c;
        const float2 de = d - e;
        const float2 mx = bw_max3(de, dc, min(b, f));
        const float2 mn = bw_min3(de, dc, max(b, f));
        diff = bw_max3(diff, mn, -mx);

        if (!edge) {
            const float2 c3 = load(cur, x, y - 3, p) + load(cur, x, y + 3, p);
            const float2 hf = floor((coef_hf[0] * (p2_0 + n2_0)
                           - coef_hf[1] * (p2_m2 + n2_m2 + p2_p2 + n2_p2)
                           + coef_hf[2] * (load(prev2, x, y - 4, p) + load(next2, x, y - 4, p)
                                         + load(prev2, x, y + 4, p) + load(next2, x, y + 4, p))) * 0.25f);
            const float2 temporal = floor((hf + coef_lf[0] * (c + e) - coef_lf[1] * c3) * (1.0f / 8192.0f));
            const float2 spatial  = floor((coef_sp[0] * (c + e) - coef_sp[1] * c3) * (1.0f / 8192.0f));
            interpol = select(spatial, temporal, abs(c - e) > temporal_diff0);
        } else {
            interpol = floor((c + e) * 0.5f);
        }
    } else {
        interpol = floor((c + e) * 0.5f);
    }

    interpol = clamp(interpol, d - diff, d + diff);
    interpol = clamp(interpol, zero, cmax);
    const float2 result = select(interpol, d, still);
    dst.write(store_value(result, p).xyyy, pos);
}

/*
 * Debanding for VideoToolbox frames, as Metal compute kernels.
 *
 * The algorithm and its integer arithmetic are those of libavfilter/vf_deband.c:
 * Copyright (c) 2015 Niklas Haas
 * Copyright (c) 2015 Paul B Mahol
 * Copyright (c) 2026 Michael Connelly
 *
 * Per sample at (x, y) of a plane, as deband_8_c and deband_16_c: the offset
 * (dx, dy) is entry y * table_width + x of the offset table, which the filter
 * builds with vf_deband.c's own code over the luma size. Every plane indexes
 * it with its own coordinates, as vf_deband.c does. The four references are at
 * (x + dx, y + dy), (x + dx, y - dy), (x - dx, y - dy), (x - dx, y + dy),
 * clamped to the plane. With blur, the sample becomes the truncated average
 * of the references when |sample - average| < threshold; without, when every
 * |sample - reference| < threshold. With coupling (deband_*_coupling_c, 4:4:4
 * only), the average replaces all three samples only when all three pass.
 *
 * Samples are read from unsigned integer textures and all arithmetic is on
 * integer code values, so the output equals that of vf_deband.c.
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

#include <metal_stdlib>
#include <metal_integer>
#include <metal_texture>

using namespace metal;

/*
 * Must match struct mtlDebandParams in vf_deband_videotoolbox.m.
 *
 * width, height: size of the plane (of the luma plane for the coupled kernel).
 * table_width:   width of the offset table, the luma width.
 * shift:         how far a sample sits above bit 0 of its container (6 for p010).
 * blur:          vf_deband's blur option.
 * thr:           vf_deband's integer thresholds for the samples of a texel:
 *                plane kernel: [0] the first channel, [1] the second;
 *                coupled kernel: [0] luma, [1] Cb, [2] Cr.
 */
struct debandParams {
    uint width;
    uint height;
    uint table_width;
    uint shift;
    uint blur;
    int  thr[3];
};

typedef texture2d<uint, access::read>  rtex;
typedef texture2d<uint, access::write> wtex;

/* The four reference positions of vf_deband.c, clamped to the plane. */
static inline void ref_pos(int2 p, int2 d, int2 last, thread uint2 r[4])
{
    r[0] = uint2(clamp(int2(p.x + d.x, p.y + d.y), int2(0), last));
    r[1] = uint2(clamp(int2(p.x + d.x, p.y - d.y), int2(0), last));
    r[2] = uint2(clamp(int2(p.x - d.x, p.y - d.y), int2(0), last));
    r[3] = uint2(clamp(int2(p.x - d.x, p.y + d.y), int2(0), last));
}

/* get_avg(): (ref0 + ref1 + ref2 + ref3) / 4, on non-negative ints. */
static inline int2 avg4(int2 a, int2 b, int2 c, int2 d)
{
    return (a + b + c + d) / 4;
}

/* Whether a sample passes, as the blur and non-blur branches of vf_deband.c. */
static inline bool2 passes(int2 src, int2 avg, int2 r0, int2 r1, int2 r2, int2 r3,
                           int2 thr, bool blur)
{
    if (blur)
        return abs(src - avg) < thr;
    return abs(src - r0) < thr && abs(src - r1) < thr &&
           abs(src - r2) < thr && abs(src - r3) < thr;
}

static inline int2 load(rtex t, uint2 pos, uint shift)
{
    return int2(t.read(pos).xy >> shift);
}

/* One plane per dispatch, one or two samples per texel (deband_8_c, deband_16_c). */
kernel void deband_plane(wtex dst [[texture(0)]],
                         rtex src [[texture(1)]],
                         device const short2 *table [[buffer(0)]],
                         constant debandParams &p   [[buffer(1)]],
                         uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;

    const int2 d    = int2(table[pos.y * p.table_width + pos.x]);
    const int2 last = int2(p.width, p.height) - 1;
    const int2 thr  = int2(p.thr[0], p.thr[1]);
    uint2 r[4];
    ref_pos(int2(pos), d, last, r);

    const int2 s  = load(src, pos,  p.shift);
    const int2 r0 = load(src, r[0], p.shift);
    const int2 r1 = load(src, r[1], p.shift);
    const int2 r2 = load(src, r[2], p.shift);
    const int2 r3 = load(src, r[3], p.shift);
    const int2 a  = avg4(r0, r1, r2, r3);

    const int2 res = select(s, a, passes(s, a, r0, r1, r2, r3, thr, bool(p.blur)));
    dst.write(uint4(uint2(res) << p.shift, 0u, 0u), pos);
}

/*
 * Two-plane 4:4:4 (nv24, p410, p416) with coupling (deband_8_coupling_c,
 * deband_16_coupling_c): luma and both chroma samples at a position are
 * replaced together, only when all three pass.
 */
kernel void deband_coupled(wtex dst_y [[texture(0)]],
                           rtex src_y [[texture(1)]],
                           wtex dst_c [[texture(2)]],
                           rtex src_c [[texture(3)]],
                           device const short2 *table [[buffer(0)]],
                           constant debandParams &p   [[buffer(1)]],
                           uint2 pos [[thread_position_in_grid]])
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;

    const int2 d    = int2(table[pos.y * p.table_width + pos.x]);
    const int2 last = int2(p.width, p.height) - 1;
    const bool blur = bool(p.blur);
    uint2 r[4];
    ref_pos(int2(pos), d, last, r);

    // Luma in .x of a pair whose .y is unused.
    const int2 ys  = int2(load(src_y, pos,  p.shift).x, 0);
    const int2 y0  = int2(load(src_y, r[0], p.shift).x, 0);
    const int2 y1  = int2(load(src_y, r[1], p.shift).x, 0);
    const int2 y2  = int2(load(src_y, r[2], p.shift).x, 0);
    const int2 y3  = int2(load(src_y, r[3], p.shift).x, 0);
    const int2 ya  = avg4(y0, y1, y2, y3);
    const bool yok = passes(ys, ya, y0, y1, y2, y3, int2(p.thr[0], 1), blur).x;

    const int2 cs  = load(src_c, pos,  p.shift);
    const int2 c0  = load(src_c, r[0], p.shift);
    const int2 c1  = load(src_c, r[1], p.shift);
    const int2 c2  = load(src_c, r[2], p.shift);
    const int2 c3  = load(src_c, r[3], p.shift);
    const int2 ca  = avg4(c0, c1, c2, c3);
    const bool2 cok = passes(cs, ca, c0, c1, c2, c3, int2(p.thr[1], p.thr[2]), blur);

    const bool all_ok = yok && cok.x && cok.y;
    dst_y.write(uint4(uint(all_ok ? ya.x : ys.x) << p.shift, 0u, 0u, 0u), pos);
    dst_c.write(uint4(uint2(all_ok ? ca : cs) << p.shift, 0u, 0u), pos);
}

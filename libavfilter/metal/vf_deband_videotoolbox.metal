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
 * integer code values, so the output equals that of vf_deband.c. The code
 * values stay where the container holds them (bit 6 up for p010): with the
 * bits below a sample cleared, differences and sums scale by the same power of
 * two, so the thresholds are scaled to match and the average is the container
 * sum over four with the bits below the sample cleared again.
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
 * width, height:   size of the luma plane, the dispatch size.
 * cwidth, cheight: size of each chroma plane.
 * table_width:     width of the offset table, the luma width.
 * mask:            the bits of a container that hold the sample (~63 for p010).
 * thr:             vf_deband's integer thresholds for luma, Cb and Cr, scaled to
 *                  the container (shifted up as the samples are).
 */
struct debandParams {
    uint width;
    uint height;
    uint cwidth;
    uint cheight;
    uint table_width;
    uint mask;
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

/* One or two samples of a texel, with any bits below the sample dropped. */
static inline int2 load(rtex t, uint2 pos, uint mask)
{
    return int2(t.read(pos).xy & mask);
}

/*
 * The source sample, the truncated average of the four references (get_avg()),
 * and whether each sample passes, as the blur and non-blur branches of
 * vf_deband.c. Blur is a template parameter: a runtime flag made the kernel
 * 8 to 17% slower (Apple M1 Max, 1080 NV12 and P010).
 */
template <bool BLUR>
static inline bool2 deband_test(rtex src, uint2 pos, int2 d, int2 last, uint mask, int2 thr,
                                thread int2 &s, thread int2 &avg)
{
    uint2 r[4];
    ref_pos(int2(pos), d, last, r);

    s = load(src, pos, mask);
    const int2 r0 = load(src, r[0], mask);
    const int2 r1 = load(src, r[1], mask);
    const int2 r2 = load(src, r[2], mask);
    const int2 r3 = load(src, r[3], mask);
    avg = int2(uint2(r0 + r1 + r2 + r3) >> 2 & mask);

    if (BLUR)
        return abs(s - avg) < thr;
    return abs(s - r0) < thr && abs(s - r1) < thr &&
           abs(s - r2) < thr && abs(s - r3) < thr;
}

/*
 * One texel of CHANNELS samples. A one-channel texel uses only .x, so the
 * compiler drops the unused lane. Writing both lanes made the kernel about
 * 30% slower without blur and 6% with (M1 Max, 1080 NV12).
 */
template <bool BLUR, uint CHANNELS>
static inline void deband_texel(wtex dst, rtex src, uint2 pos, int2 d, int2 last, uint mask, int2 thr)
{
    int2 s, avg;
    const bool2 ok  = deband_test<BLUR>(src, pos, d, last, mask, thr, s, avg);
    const int2  res = select(s, avg, ok);

    if (CHANNELS == 1)
        dst.write(uint4(uint(res.x), 0u, 0u, 0u), pos);
    else
        dst.write(uint4(uint2(res), 0u, 0u), pos);
}

/*
 * All planes in one dispatch over the luma size (deband_8_c, deband_16_c per
 * plane). The chroma sample at (x, y) uses table entry (x, y), as the luma
 * sample at (x, y) does, so the luma thread there does both and the entry is
 * read once. One dispatch instead of one per plane took 15 to 23% off the
 * kernel time at 1080 (M1 Max). PLANES is 2 (luma, CbCr) or 3 (yuv420p).
 */
template <bool BLUR, uint PLANES>
static inline void deband_planes(wtex dst_y, rtex src_y, wtex dst_u, rtex src_u, wtex dst_v, rtex src_v,
                                 device const short2 *table, constant debandParams &p, uint2 pos)
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;

    const int2 d = int2(table[pos.y * p.table_width + pos.x]);
    deband_texel<BLUR, 1>(dst_y, src_y, pos, d, int2(p.width, p.height) - 1, p.mask, int2(p.thr[0], 1));

    if (pos.x >= p.cwidth || pos.y >= p.cheight)
        return;
    const int2 last = int2(p.cwidth, p.cheight) - 1;
    if (PLANES == 2) {
        deband_texel<BLUR, 2>(dst_u, src_u, pos, d, last, p.mask, int2(p.thr[1], p.thr[2]));
    } else {
        deband_texel<BLUR, 1>(dst_u, src_u, pos, d, last, p.mask, int2(p.thr[1], 1));
        deband_texel<BLUR, 1>(dst_v, src_v, pos, d, last, p.mask, int2(p.thr[2], 1));
    }
}

#define DEBAND_TWO_PLANES(name, blur)                                                          \
kernel void name(wtex dst_y [[texture(0)]], rtex src_y [[texture(1)]],                          \
                 wtex dst_c [[texture(2)]], rtex src_c [[texture(3)]],                          \
                 device const short2 *table [[buffer(0)]], constant debandParams &p [[buffer(1)]], \
                 uint2 pos [[thread_position_in_grid]])                                         \
{                                                                                               \
    deband_planes<blur, 2>(dst_y, src_y, dst_c, src_c, dst_c, src_c, table, p, pos);           \
}

#define DEBAND_THREE_PLANES(name, blur)                                                        \
kernel void name(wtex dst_y [[texture(0)]], rtex src_y [[texture(1)]],                          \
                 wtex dst_u [[texture(2)]], rtex src_u [[texture(3)]],                          \
                 wtex dst_v [[texture(4)]], rtex src_v [[texture(5)]],                          \
                 device const short2 *table [[buffer(0)]], constant debandParams &p [[buffer(1)]], \
                 uint2 pos [[thread_position_in_grid]])                                         \
{                                                                                               \
    deband_planes<blur, 3>(dst_y, src_y, dst_u, src_u, dst_v, src_v, table, p, pos);           \
}

DEBAND_TWO_PLANES(deband_blur, true)
DEBAND_TWO_PLANES(deband_noblur, false)
DEBAND_THREE_PLANES(deband_planar_blur, true)
DEBAND_THREE_PLANES(deband_planar_noblur, false)

/*
 * Two-plane 4:4:4 (nv24, p410, p416) with coupling (deband_8_coupling_c,
 * deband_16_coupling_c): luma and both chroma samples at a position are
 * replaced together, only when all three pass.
 */
template <bool BLUR>
static inline void deband_coupled(wtex dst_y, rtex src_y, wtex dst_c, rtex src_c,
                                  device const short2 *table, constant debandParams &p, uint2 pos)
{
    if (pos.x >= p.width || pos.y >= p.height)
        return;

    const int2 d    = int2(table[pos.y * p.table_width + pos.x]);
    const int2 last = int2(p.width, p.height) - 1;
    int2 ys, ya, cs, ca;

    // Luma in .x of a pair whose .y is unused.
    const bool  yok = deband_test<BLUR>(src_y, pos, d, last, p.mask, int2(p.thr[0], 1), ys, ya).x;
    const bool2 cok = deband_test<BLUR>(src_c, pos, d, last, p.mask, int2(p.thr[1], p.thr[2]), cs, ca);

    const bool all_ok = yok && cok.x && cok.y;
    dst_y.write(uint4(uint(all_ok ? ya.x : ys.x), 0u, 0u, 0u), pos);
    dst_c.write(uint4(uint2(all_ok ? ca : cs), 0u, 0u), pos);
}

#define DEBAND_COUPLED(name, blur)                                                             \
kernel void name(wtex dst_y [[texture(0)]], rtex src_y [[texture(1)]],                          \
                 wtex dst_c [[texture(2)]], rtex src_c [[texture(3)]],                          \
                 device const short2 *table [[buffer(0)]], constant debandParams &p [[buffer(1)]], \
                 uint2 pos [[thread_position_in_grid]])                                         \
{                                                                                               \
    deband_coupled<blur>(dst_y, src_y, dst_c, src_c, table, p, pos);                            \
}

DEBAND_COUPLED(deband_coupled_blur, true)
DEBAND_COUPLED(deband_coupled_noblur, false)

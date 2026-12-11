/*
 * Deblocking for VideoToolbox frames, as Metal compute kernels.
 *
 * The arithmetic and the edge order are those of libavfilter/vf_deblock.c,
 * which implements "A Simple and Efficient Deblocking Algorithm for Low
 * Bit-Rate Video Coding":
 * Copyright (c) 2018 Paul B Mahol
 *
 * The texture plumbing follows libavfilter/metal/vf_yadif_videotoolbox.metal:
 * Copyright (C) 2018 Philip Langdale <philipl@overt.org>
 *               2020 Aman Karmani <aman@tmm1.net>
 *               2020 Stefan Dyulgerov <stefan.dyulgerov@gmail.com>
 *
 * Copyright (c) 2026 Michael Connelly
 *
 * Samples are read from unsigned integer textures, any layout of one or two
 * samples per texel, so no sample value passes through a float conversion.
 *
 * Changes from the C: ported to the Metal Shading Language; one edge filter
 * per line serves both directions; edges are regrouped from vf_deblock's
 * raster order into dispatches that give the same result (below); samples are
 * read from and written to unsigned integer textures, any layout of one or
 * two samples per texel, 8 to 16 bits.
 *
 * Exactness. vf_deblock filters the plane in place, block row by block row:
 * the vertical edges of the first block row, then for each later block row
 * its horizontal edge followed by its vertical edges, left to right. Later
 * edges read samples earlier edges have changed, so the order is part of the
 * result. Two more properties of vf_deblock.c shape the kernels:
 *
 *   - In deblockv*_weak and deblockv*_strong, a row that fails the threshold
 *     test skips "dst += dst_linesize" along with the filter (the continue
 *     comes first), so every later iteration retests the same unchanged row.
 *     A vertical edge therefore filters the rows of its block from the top
 *     down to the first row that fails, and none after it. Horizontal edges
 *     index by x and filter every column that passes.
 *   - The strong filter touches 3 samples before an edge and 3 from it, the
 *     weak filter 2 and 2.
 *
 * Parallel path (weak at any block size, strong from block 6). The columns a
 * vertical edge touches form a strip that no other vertical edge touches,
 * and a horizontal edge works column by column. So each strip is independent
 * of every other: deblock_strips walks one strip down the plane, block row by
 * block row, horizontal edge then vertical edge, exactly in vf_deblock's
 * order, one SIMD group per strip. The columns outside every strip only see horizontal edges, which
 * deblock_hcols does in parallel. Both work in place on a work buffer that
 * deblock_load fills and deblock_store empties.
 *
 * Wavefront path (strong at block 4 or 5). A strip overlaps the next one, so
 * each edge depends on the one before it in the row, and on the block row
 * above. The wavefront kernels run vf_deblock's own order: a tile (block
 * column i, block row j) depends only on tiles (i-1, j), (i, j-1) and
 * (i+1, j-1), so every tile with the same i + 2j can run at once. One
 * threadgroup per plane component. At block 4 and 5, deblock_wave_tiles does
 * a whole tile per thread in registers, on a work buffer stored in wavefront
 * order (below). deblock_wave works at any block size, and is slower.
 *
 * All arithmetic is on integer code values in int, with C's truncating
 * division, as in vf_deblock. Results are bit-identical to it.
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

/* Function constant 0: the strong filter (vf_deblock's default) or the weak one. */
constant bool STRONG [[function_constant(0)]];
/* Function constant 1: the block size deblock_wave_tiles is built for, 4 or 5. */
constant int BLOCK [[function_constant(1)]];
/* Function constant 2: deblock_load and deblock_store use the wavefront order. */
constant bool WAVE_ORDER [[function_constant(2)]];

/* Samples an edge filter touches before the edge (L) and from it (L).
 * The edge sample is p[L]; the line is p[0] .. p[N - 1]. */
constant int L = STRONG ? 3 : 2;
constant int N = 2 * L;

/* Must match struct mtlDeblockParams in vf_deblock_videotoolbox.m. */
struct deblockParams {
    int width;       // plane size in samples
    int height;
    int block;
    int ncomp;       // samples per texel, 1 or 2
    int comp_mask;   // bit c: filter component c of this plane
    int nb_hedges;   // horizontal edges at y = j * block, 1 <= j <= nb_hedges
    int nb_vedges;   // vertical edges at x = k * block, 1 <= k <= nb_vedges
    int ath, bth, gth, dth;
    int maxv;
    int shift;       // code = texel >> shift
    uint offset[2];  // start of each component in the work buffer, in samples
};

/* A lane is one component of one plane in the work buffer (deblock_wave). */
struct deblockLane {
    uint offset;
    int width;
    int height;
    int nb_hedges;
    int nb_vedges;
};

/*
 * vf_deblock's edge test and filter on one line across an edge.
 * Strong: deblock[hv]*_strong, samples A..F = p[0..5], edge between p[2] and p[3].
 * Weak:   deblock[hv]*_weak,   samples A..D = p[0..3], edge between p[1] and p[2].
 */
static bool line_passes(thread const int *p, int ath, int bth, int gth, int dth)
{
    if (STRONG)
        return abs(p[3] - p[2]) < ath && abs(p[2] - p[1]) < bth &&
               abs(p[4] - p[5]) < gth && abs(p[3] - p[4]) < dth;
    return abs(p[2] - p[1]) < ath && abs(p[1] - p[0]) < bth && abs(p[2] - p[3]) < gth;
}

static void filter_line(thread int *p, int maxv)
{
    if (STRONG) {
        const int delta = p[3] - p[2];
        p[0] = clamp(p[0] + delta / 8, 0, maxv);
        p[1] = clamp(p[1] + delta / 4, 0, maxv);
        p[2] = clamp(p[2] + delta / 2, 0, maxv);
        p[3] = clamp(p[3] - delta / 2, 0, maxv);
        p[4] = clamp(p[4] - delta / 4, 0, maxv);
        p[5] = clamp(p[5] - delta / 8, 0, maxv);
    } else {
        const int delta = p[2] - p[1];
        p[0] = clamp(p[0] + delta / 8, 0, maxv);
        p[1] = clamp(p[1] + delta / 2, 0, maxv);
        p[2] = clamp(p[2] - delta / 2, 0, maxv);
        p[3] = clamp(p[3] - delta / 8, 0, maxv);
    }
}

/* One horizontal-edge line: the column through (x, edge row y), in place. */
static void hedge_column(device ushort *plane, int W, int x, int y, constant deblockParams &P)
{
    device ushort *col = plane + (y - L) * W + x;
    int p[6];
    for (int k = 0; k < N; k++)
        p[k] = col[k * W];
    if (!line_passes(p, P.ath, P.bth, P.gth, P.dth))
        return;
    filter_line(p, P.maxv);
    for (int k = 0; k < N; k++)
        col[k * W] = ushort(p[k]);
}

/* One vertical-edge segment: rows y0 .. y0 + n - 1 at edge column x, in place,
 * stopping at the first row that fails (see the header). */
static void vedge_segment(device ushort *plane, int W, int x, int y0, int n, constant deblockParams &P)
{
    device ushort *row = plane + y0 * W + x - L;
    for (int r = 0; r < n; r++, row += W) {
        int p[6];
        for (int k = 0; k < N; k++)
            p[k] = row[k];
        if (!line_passes(p, P.ath, P.bth, P.gth, P.dth))
            return;
        filter_line(p, P.maxv);
        for (int k = 0; k < N; k++)
            row[k] = ushort(p[k]);
    }
}

/* ---- Wavefront order ---- */

/*
 * The work buffer of the block 4 and 5 wavefront holds a plane component in
 * wavefront order: the tiles of step t (i + 2j = t) one after another by j,
 * each tile's block x block samples in raster order, partial tiles padded.
 * A step then reads and writes a few runs of neighboring tiles instead of
 * block rows of every tile. Wb and Hb are the plane's size in tiles.
 */
static int wave_first_row(int t, int Wb)
{
    const int a = t - (Wb - 1);
    return a <= 0 ? 0 : (a + 1) / 2;
}

static int wave_tiles(int t, int Wb, int Hb)
{
    return max(0, min(Hb - 1, t / 2) - wave_first_row(t, Wb) + 1);
}

/* Tiles of the steps before t: Wb for each block row that is complete by then,
 * t - 2j for each one that has started. */
static int wave_tiles_before(int t, int Wb, int Hb)
{
    const int full = t >= Wb ? min(Hb - 1, (t - Wb) / 2) : -1;
    const int last = t >= 1 ? min(Hb - 1, (t - 1) / 2) : -1;
    const int n = max(0, last - full);
    return Wb * (full + 1) + n * t - (full + 1 + last) * n;
}

static uint work_index(constant deblockParams &P, uint2 pos)
{
    if (!WAVE_ORDER)
        return pos.y * uint(P.width) + pos.x;
    const int B = P.block, x = int(pos.x), y = int(pos.y);
    const int Wb = (P.width + B - 1) / B, Hb = (P.height + B - 1) / B;
    const int i = x / B, j = y / B, t = i + 2 * j;
    const int tile = wave_tiles_before(t, Wb, Hb) + j - wave_first_row(t, Wb);
    return uint(tile * B * B + (y - j * B) * B + x - i * B);
}

/* ---- Work buffer in and out ---- */

static void load_texel(texture2d<uint, access::read> src, device ushort *work,
                       constant deblockParams &P, uint2 pos)
{
    if (int(pos.x) >= P.width || int(pos.y) >= P.height)
        return;
    const uint4 v = src.read(pos);
    const uint k = work_index(P, pos);
    for (int c = 0; c < P.ncomp; c++)
        work[P.offset[c] + k] = ushort(v[c] >> P.shift);
}

static void store_texel(device const ushort *work, texture2d<uint, access::write> dst,
                        constant deblockParams &P, uint2 pos)
{
    if (int(pos.x) >= P.width || int(pos.y) >= P.height)
        return;
    const uint k = work_index(P, pos);
    uint4 v = 0;
    for (int c = 0; c < P.ncomp; c++)
        v[c] = uint(work[P.offset[c] + k]) << P.shift;
    dst.write(v, pos);
}

kernel void deblock_load(texture2d<uint, access::read> src [[texture(0)]],
                         device ushort *work               [[buffer(0)]],
                         constant deblockParams &P         [[buffer(1)]],
                         uint2 pos [[thread_position_in_grid]])
{
    load_texel(src, work, P, pos);
}

kernel void deblock_store(device const ushort *work           [[buffer(0)]],
                          constant deblockParams &P           [[buffer(1)]],
                          texture2d<uint, access::write> dst  [[texture(0)]],
                          uint2 pos [[thread_position_in_grid]])
{
    store_texel(work, dst, P, pos);
}

/* Both planes of a two-plane frame in one dispatch: one thread per chroma
 * texel, which also does the luma texels it covers. */
kernel void deblock_load_fused(texture2d<uint, access::read> src0 [[texture(0)]],
                               texture2d<uint, access::read> src1 [[texture(1)]],
                               device ushort *work                [[buffer(0)]],
                               constant deblockParams &P0         [[buffer(1)]],
                               constant deblockParams &P1         [[buffer(2)]],
                               constant uint2 &sub                [[buffer(3)]],
                               uint2 pos [[thread_position_in_grid]])
{
    if (int(pos.x) >= P1.width || int(pos.y) >= P1.height)
        return;
    for (uint dy = 0; dy < sub.y; dy++)
        for (uint dx = 0; dx < sub.x; dx++)
            load_texel(src0, work, P0, pos * sub + uint2(dx, dy));
    load_texel(src1, work, P1, pos);
}

kernel void deblock_store_fused(device const ushort *work           [[buffer(0)]],
                                constant deblockParams &P0          [[buffer(1)]],
                                constant deblockParams &P1          [[buffer(2)]],
                                constant uint2 &sub                 [[buffer(3)]],
                                texture2d<uint, access::write> dst0 [[texture(0)]],
                                texture2d<uint, access::write> dst1 [[texture(1)]],
                                uint2 pos [[thread_position_in_grid]])
{
    if (int(pos.x) >= P1.width || int(pos.y) >= P1.height)
        return;
    for (uint dy = 0; dy < sub.y; dy++)
        for (uint dx = 0; dx < sub.x; dx++)
            store_texel(work, dst0, P0, pos * sub + uint2(dx, dy));
    store_texel(work, dst1, P1, pos);
}

/* ---- Parallel path ---- */

/*
 * One SIMD group per vertical edge and component (grid nb_vedges * simd width
 * by ncomp): the strip of columns x - L .. x + L - 1, from the top of the plane to
 * the bottom, block row by block row, in vf_deblock's order. Per block row,
 * lanes 0 .. N - 1 filter the horizontal edge on one column each; then each
 * lane tests one row of the vertical edge, the lanes share the results through
 * threadgroup memory to find the first row that fails, and the rows above it
 * are filtered (see the header). Only simdgroup_barrier is used, no SIMD vote
 * or shuffle functions, so it runs on every Apple GPU family. The strip is a
 * chain from top to bottom, so the lanes cut its latency, not its length.
 */
kernel void deblock_strips(device ushort *work        [[buffer(0)]],
                           constant deblockParams &P  [[buffer(1)]],
                           uint2 pos    [[thread_position_in_grid]],
                           uint  lane   [[thread_index_in_simdgroup]],
                           uint  lanes  [[threads_per_simdgroup]],
                           uint  group  [[simdgroup_index_in_threadgroup]])
{
    threadgroup uchar fails[1024];
    threadgroup uchar *flag = fails + group * lanes;
    const int k = int(pos.x / lanes) + 1, c = int(pos.y);
    if (k > P.nb_vedges || c >= P.ncomp || !((P.comp_mask >> c) & 1))
        return;
    const int B = P.block, W = P.width, H = P.height, x = k * B;
    device ushort *plane = work + P.offset[c];

    for (int y = 0; y < H; y += B) {
        if (y > 0 && y / B <= P.nb_hedges) {
            if (int(lane) < N)
                hedge_column(plane, W, x - L + int(lane), y, P);
            simdgroup_barrier(mem_flags::mem_device);
        }
        const int n = min(B, H - y);
        for (int r0 = 0; r0 < n; r0 += int(lanes)) {
            const int r = r0 + int(lane);
            device ushort *row = plane + (y + r) * W + x - L;
            int p[6];
            bool fail = false;
            if (r < n) {
                for (int i = 0; i < N; i++)
                    p[i] = row[i];
                fail = !line_passes(p, P.ath, P.bth, P.gth, P.dth);
            }
            flag[lane] = fail;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            int first = int(lanes);
            for (int i = int(lanes) - 1; i >= 0; i--)
                if (flag[i])
                    first = i;
            const bool failed = first < int(lanes);
            if (r < n && int(lane) < first) {
                filter_line(p, P.maxv);
                for (int i = 0; i < N; i++)
                    row[i] = ushort(p[i]);
            }
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (failed)
                break;
        }
    }
}

/* The columns outside every strip, left to right: block - L of them before the
 * first strip, block - N between two strips, and the rest after the last. Must
 * match hcols_count() in vf_deblock_videotoolbox.m. Vertical edges sit at every
 * multiple of block from block on, as in vf_deblock. nb_vedges stops before an
 * edge whose last sample would lie past the plane: vf_deblock reads past the
 * row there (widths of k * block + 1, and k * block + 2 for the strong filter),
 * so that edge is skipped and its columns are counted here. */
static int hcols_x(constant deblockParams &P, int n)
{
    const int B = P.block, lead = B - L, gap = B - N;
    if (!P.nb_vedges || n < lead)
        return n;
    n -= lead;
    if (n < (P.nb_vedges - 1) * gap)
        return (n / gap + 1) * B + L + n % gap;
    return P.nb_vedges * B + L + n - (P.nb_vedges - 1) * gap;
}

/* Horizontal edges on the columns outside every strip: one thread per such
 * column, edge and component (grid columns x nb_hedges * ncomp). */
kernel void deblock_hcols(device ushort *work        [[buffer(0)]],
                          constant deblockParams &P  [[buffer(1)]],
                          constant int &cols         [[buffer(2)]],
                          uint2 pos [[thread_position_in_grid]])
{
    const int j = int(pos.y) % P.nb_hedges + 1, c = int(pos.y) / P.nb_hedges;
    if (int(pos.x) >= cols || c >= P.ncomp || !((P.comp_mask >> c) & 1))
        return;
    hedge_column(work + P.offset[c], P.width, hcols_x(P, int(pos.x)), j * P.block, P);
}

/* ---- Wavefront path: vf_deblock's own order, for any block size ---- */

/*
 * One threadgroup per lane (plane component), between deblock_load and
 * deblock_store. Tile (i, j) is vf_deblock's unit of work for block column i
 * of block row j: the horizontal edge at row j * block over the tile's
 * columns, then the vertical edge at column i * block over the tile's rows.
 * Step t runs every tile with i + 2j = t: horizontal parts first, one thread
 * per column, then vertical parts, one thread per tile.
 */
kernel void deblock_wave(device ushort *work            [[buffer(0)]],
                         constant deblockParams &P      [[buffer(1)]],
                         constant deblockLane *lanes    [[buffer(2)]],
                         uint lane_index [[threadgroup_position_in_grid]],
                         uint tid        [[thread_index_in_threadgroup]],
                         uint nthreads   [[threads_per_threadgroup]])
{
    const deblockLane lane = lanes[lane_index];
    const int B  = P.block;
    const int W  = lane.width, H = lane.height;
    const int Wb = (W + B - 1) / B;
    const int Hb = (H + B - 1) / B;
    const int tmax = (Wb - 1) + 2 * (Hb - 1);
    device ushort *plane = work + lane.offset;

    for (int t = 0; t <= tmax; t++) {
        const int a   = t - (Wb - 1);
        const int jlo = a <= 0 ? 0 : (a + 1) / 2;
        const int jhi = min(Hb - 1, t / 2);
        const int tiles = max(0, jhi - jlo + 1);

        for (int item = int(tid); item < tiles * B; item += int(nthreads)) {
            const int j = jlo + item / B;
            const int x = (t - 2 * j) * B + item % B;
            if (j >= 1 && j <= lane.nb_hedges && x < W)
                hedge_column(plane, W, x, j * B, P);
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int item = int(tid); item < tiles; item += int(nthreads)) {
            const int j = jlo + item;
            const int i = t - 2 * j;
            if (i >= 1 && i <= lane.nb_vedges)
                vedge_segment(plane, W, i * B, j * B, min(B, H - j * B), P);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/*
 * The wavefront at block 4 and 5 (BLOCK): one thread per tile, on a work buffer
 * in wavefront order. A tile's horizontal edge touches the last L rows of the
 * tile above, its vertical edge the last L columns of the tile to the left,
 * and both touch the tile itself. The thread reads those three parts into a
 * (BLOCK + L) square, runs the two edges there in vf_deblock's order and writes
 * them back. The tiles of one step do not share samples, and the tile above
 * and the one to the left were last written one and two steps before.
 */
kernel void deblock_wave_tiles(device ushort *work            [[buffer(0)]],
                               constant deblockParams &P      [[buffer(1)]],
                               constant deblockLane *lanes    [[buffer(2)]],
                               uint lane_index [[threadgroup_position_in_grid]],
                               uint tid        [[thread_index_in_threadgroup]],
                               uint nthreads   [[threads_per_threadgroup]])
{
    const deblockLane lane = lanes[lane_index];
    const int W = lane.width, H = lane.height, BB = BLOCK * BLOCK;
    const int Wb = (W + BLOCK - 1) / BLOCK, Hb = (H + BLOCK - 1) / BLOCK;
    const int tmax = (Wb - 1) + 2 * (Hb - 1);
    device ushort *plane = work + lane.offset;

    for (int t = 0; t <= tmax; t++) {
        const int jlo = wave_first_row(t, Wb), tiles = wave_tiles(t, Wb, Hb);
        // First tile of steps t, t - 1 (left neighbors) and t - 2 (upper ones).
        device ushort *step0 = plane + wave_tiles_before(t, Wb, Hb) * BB;
        device ushort *step1 = t >= 1 ? plane + wave_tiles_before(t - 1, Wb, Hb) * BB : plane;
        device ushort *step2 = t >= 2 ? plane + wave_tiles_before(t - 2, Wb, Hb) * BB : plane;
        const int jlo1 = t >= 1 ? wave_first_row(t - 1, Wb) : 0;
        const int jlo2 = t >= 2 ? wave_first_row(t - 2, Wb) : 0;

        for (int item = int(tid); item < tiles; item += int(nthreads)) {
            const int j = jlo + item, i = t - 2 * j;
            const bool hedge = j >= 1 && j <= lane.nb_hedges;
            const bool vedge = i >= 1 && i <= lane.nb_vedges;
            if (!hedge && !vedge)
                continue;
            device ushort *self = step0 + item * BB;
            device ushort *up   = hedge ? step2 + (j - 1 - jlo2) * BB : self;
            device ushort *left = vedge ? step1 + (j - jlo1) * BB : self;
            // s[r][c] is sample (i * BLOCK - L + c, j * BLOCK - L + r). Its top-left
            // L x L corner belongs to the tile up and to the left, which neither
            // edge touches, so it is never read.
            int s[8][8];
            #pragma unroll
            for (int r = 0; r < BLOCK; r++)
                #pragma unroll
                for (int c = 0; c < BLOCK; c++)
                    s[L + r][L + c] = self[r * BLOCK + c];
            if (hedge) {
                #pragma unroll
                for (int r = 0; r < L; r++)
                    #pragma unroll
                    for (int c = 0; c < BLOCK; c++)
                        s[r][L + c] = up[(BLOCK - L + r) * BLOCK + c];
            }
            if (vedge) {
                #pragma unroll
                for (int r = 0; r < BLOCK; r++)
                    #pragma unroll
                    for (int c = 0; c < L; c++)
                        s[L + r][c] = left[r * BLOCK + BLOCK - L + c];
            }

            if (hedge) {
                const int cols = min(BLOCK, W - i * BLOCK);
                #pragma unroll
                for (int c = 0; c < BLOCK; c++) {
                    int p[6];
                    #pragma unroll
                    for (int k = 0; k < N; k++)
                        p[k] = s[k][L + c];
                    if (c < cols && line_passes(p, P.ath, P.bth, P.gth, P.dth)) {
                        filter_line(p, P.maxv);
                        #pragma unroll
                        for (int k = 0; k < N; k++)
                            s[k][L + c] = p[k];
                    }
                }
            }
            if (vedge) {
                // Down to the first row that fails (see the header).
                const int rows = min(BLOCK, H - j * BLOCK);
                bool go = true;
                #pragma unroll
                for (int r = 0; r < BLOCK; r++) {
                    int p[6];
                    #pragma unroll
                    for (int k = 0; k < N; k++)
                        p[k] = s[L + r][k];
                    go = go && r < rows && line_passes(p, P.ath, P.bth, P.gth, P.dth);
                    if (go) {
                        filter_line(p, P.maxv);
                        #pragma unroll
                        for (int k = 0; k < N; k++)
                            s[L + r][k] = p[k];
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < BLOCK; r++)
                #pragma unroll
                for (int c = 0; c < BLOCK; c++)
                    self[r * BLOCK + c] = ushort(s[L + r][L + c]);
            if (hedge) {
                #pragma unroll
                for (int r = 0; r < L; r++)
                    #pragma unroll
                    for (int c = 0; c < BLOCK; c++)
                        up[(BLOCK - L + r) * BLOCK + c] = ushort(s[r][L + c]);
            }
            if (vedge) {
                #pragma unroll
                for (int r = 0; r < BLOCK; r++)
                    #pragma unroll
                    for (int c = 0; c < L; c++)
                        left[r * BLOCK + BLOCK - L + c] = ushort(s[L + r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

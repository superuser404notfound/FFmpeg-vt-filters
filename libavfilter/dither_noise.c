/*
 * Copyright (c) 2013 Wessel Dankers <wsl@fruit.je>
 * Copyright (c) 2026 Michael Connelly
 *
 * Dither matrices: blue noise and ordered (Bayer).
 *
 * The blue noise generator is Wessel Dankers'. It comes from mpv, by way of
 * libplacebo (src/dither.c at commit cb1ad12c, LGPL-2.1-or-later), where it is
 * "taken from mpv, under the same license". The Bayer matrix follows
 * libplacebo's pl_generate_bayer_matrix (Niklas Haas), the fixed ordered
 * matrix the bit math of PL_DITHER_ORDERED_FIXED in its
 * src/shaders/dithering.c.
 *
 * Changes from libplacebo's src/dither.c: the matrices are written as integer
 * ranks (k) instead of floats (k / size^2); ties are broken with a fixed
 * linear congruential generator instead of rand(), so the matrix is the same
 * on every run and every platform with the same libm; the work arrays are
 * sized for the requested matrix, not the largest one; the kernel is added
 * and the smallest total found in one pass, with the minimum kept per block,
 * and placed points are pinned at the largest total instead of flagged. The
 * choice at every step is the same, so the matrix is too.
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

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "libavutil/macros.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"

#include "dither_noise.h"

typedef uint32_t index_t;

typedef struct NoiseContext {
    unsigned sizeb, size, size2;
    unsigned gauss_radius;
    unsigned gauss_middle;
    uint64_t *gauss;    /* twice: the kernel, then the kernel again */
    index_t  *randomat;
    uint64_t *gaussmat;
    uint64_t *blockmin; /* the smallest total of a free point, per BLOCK points */
    index_t  *unimat;
    uint32_t  seed;
} NoiseContext;

#define WRAP_SIZE2(k, x) ((index_t)((index_t)(x) & ((k)->size2 - 1)))
#define XY(k, x, y)      ((index_t)(((x) | ((y) << (k)->sizeb))))
#define BLOCK(k)         FFMIN(64, (k)->size2)

/* Replaces rand() in the original. Numerical Recipes' LCG, top bits. */
static unsigned next_random(NoiseContext *k)
{
    k->seed = k->seed * 1664525u + 1013904223u;
    return k->seed >> 8;
}

static void makegauss(NoiseContext *k)
{
    unsigned gauss_size, gauss_size2;
    double sigma;

    k->gauss_radius = k->size / 2 - 1;
    k->gauss_middle = XY(k, k->gauss_radius, k->gauss_radius);

    gauss_size  = k->gauss_radius * 2 + 1;
    gauss_size2 = gauss_size * gauss_size;

    memset(k->gauss, 0, k->size2 * sizeof(*k->gauss));

    sigma = -log(1.5 / (double) UINT64_MAX * gauss_size2) / k->gauss_radius;

    for (index_t gy = 0; gy <= k->gauss_radius; gy++) {
        for (index_t gx = 0; gx <= gy; gx++) {
            int cx = (int)gx - (int)k->gauss_radius;
            int cy = (int)gy - (int)k->gauss_radius;
            int sq = cx * cx + cy * cy;
            double e = exp(-sqrt(sq) * sigma);
            uint64_t v = e / gauss_size2 * (double) UINT64_MAX;
            k->gauss[XY(k, gx, gy)] =
                k->gauss[XY(k, gy, gx)] =
                k->gauss[XY(k, gx, gauss_size - 1 - gy)] =
                k->gauss[XY(k, gy, gauss_size - 1 - gx)] =
                k->gauss[XY(k, gauss_size - 1 - gx, gy)] =
                k->gauss[XY(k, gauss_size - 1 - gy, gx)] =
                k->gauss[XY(k, gauss_size - 1 - gx, gauss_size - 1 - gy)] =
                k->gauss[XY(k, gauss_size - 1 - gy, gauss_size - 1 - gx)] = v;
        }
    }
}

/*
 * setbit() in the original: adds the kernel centred on c to every total. It
 * also keeps the smallest total per block and returns the smallest of all,
 * so getmin() only reads the blocks that have it. A placed point is pinned at
 * UINT64_MAX by a saturating add; the whole kernel sums to less than that, so
 * no free total gets there, and a placed point is never the smallest. (The
 * original kept a flag per point; the totals of placed points are never read.)
 */
static uint64_t setbit(NoiseContext *k, index_t c)
{
    const uint64_t *restrict g = k->gauss + WRAP_SIZE2(k, k->gauss_middle + k->size2 - c);
    uint64_t *restrict m = k->gaussmat;
    const index_t block = BLOCK(k);
    uint64_t min = UINT64_MAX;

    m[c] = UINT64_MAX;
    for (index_t b = 0; b < k->size2; b += block) {
        uint64_t bmin = UINT64_MAX;
        for (index_t i = b; i < b + block; i++) {
            const uint64_t t = m[i] + g[i];
            m[i] = t < m[i] ? UINT64_MAX : t;
            bmin = FFMIN(bmin, m[i]);
        }
        k->blockmin[b / block] = bmin;
        min = FFMIN(min, bmin);
    }
    return min;
}

/* The original's getmin(), given the smallest total: the free points that
 * have it, in increasing order, and the same choice among them. */
static index_t getmin(NoiseContext *k, uint64_t min)
{
    const index_t block = BLOCK(k);
    index_t resnum = 0;

    for (index_t b = 0; b < k->size2; b += block) {
        if (k->blockmin[b / block] != min)
            continue;
        for (index_t c = b; c < b + block; c++) {
            if (k->gaussmat[c] == min)
                k->randomat[resnum++] = c;
        }
    }
    if (resnum == 1)
        return k->randomat[0];
    if (resnum == k->size2)
        return k->size2 / 2;
    return k->randomat[next_random(k) % resnum];
}

int ff_dither_blue_noise(uint16_t *out, int sizeb)
{
    NoiseContext k = { 0 };
    uint64_t min;
    int ret = 0;

    if (sizeb < 1 || sizeb > FF_DITHER_MAX_SIZEB)
        return AVERROR(EINVAL);

    k.sizeb = sizeb;
    k.size  = 1u << sizeb;
    k.size2 = k.size * k.size;
    k.seed  = 1;
    k.gauss    = av_malloc_array(2 * k.size2, sizeof(*k.gauss));
    k.gaussmat = av_calloc(k.size2, sizeof(*k.gaussmat));
    k.randomat = av_malloc_array(k.size2, sizeof(*k.randomat));
    k.blockmin = av_calloc(k.size2 / BLOCK(&k), sizeof(*k.blockmin));
    k.unimat   = av_malloc_array(k.size2, sizeof(*k.unimat));
    if (!k.gauss || !k.gaussmat || !k.randomat || !k.blockmin || !k.unimat) {
        ret = AVERROR(ENOMEM);
        goto end;
    }

    makegauss(&k);
    /* The kernel twice, so setbit() reads it from any offset without a wrap. */
    memcpy(k.gauss + k.size2, k.gauss, k.size2 * sizeof(*k.gauss));
    min = 0; /* every total starts at 0, every point is free */
    for (index_t c = 0; c < k.size2; c++) {
        index_t r = getmin(&k, min);
        min = setbit(&k, r);
        k.unimat[r] = c;
    }
    for (index_t y = 0; y < k.size; y++)
        for (index_t x = 0; x < k.size; x++)
            out[x + y * k.size] = k.unimat[XY(&k, x, y)];

end:
    av_freep(&k.gauss);
    av_freep(&k.gaussmat);
    av_freep(&k.randomat);
    av_freep(&k.blockmin);
    av_freep(&k.unimat);
    return ret;
}

void ff_dither_bayer(uint16_t *out, int sizeb)
{
    const int size = 1 << sizeb;

    out[0] = 0;
    for (int sz = 1; sz < size; sz *= 2) {
        /* libplacebo adds i / (4 * sz^2); in ranks of 1 / size^2 that is
         * i * (size / (2 * sz))^2, an integer. */
        const int step = (size / (2 * sz)) * (size / (2 * sz));
        for (int y = 0; y < sz; y++) {
            for (int x = 0; x < sz; x++) {
                const int offsets[] = { 0, sz * size + sz, sz, sz * size };
                const int pos = y * size + x;
                for (int i = 1; i < 4; i++)
                    out[pos + offsets[i]] = out[pos] + i * step;
            }
        }
    }
}

void ff_dither_ordered_fixed(uint16_t *out)
{
    for (uint32_t y = 0; y < 16; y++) {
        for (uint32_t x = 0; x < 16; x++) {
            /* libplacebo's GLSL, on the vector (x ^ y, y) */
            uint32_t a = x ^ y, c = y, b;
            a = (a | a << 2) & 0x33333333u;
            a = (a | a << 1) & 0x55555555u;
            c = (c | c << 2) & 0x33333333u;
            c = (c | c << 1) & 0x55555555u;
            b = a + (c << 1);
            b = ((b * 0x0802u) & 0x22110u) | ((b * 0x8020u) & 0x88440u);
            b = 0x10101u * b;
            out[y * 16 + x] = (b >> 16) & 0xFFu;
        }
    }
}

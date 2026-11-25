/*
 * Copyright (c) 2013 Wessel Dankers <wsl@fruit.je>
 * Copyright (c) 2026 Michael Connelly
 *
 * Dither matrices: blue noise and ordered (Bayer).
 *
 * The blue noise generator is Wessel Dankers'. It comes from mpv, by way of
 * libplacebo (src/dither.c at commit cb1ad12c, LGPL-2.1-or-later), where it is
 * "taken from mpv, under the same license". The Bayer matrix follows
 * libplacebo's pl_generate_bayer_matrix (Niklas Haas).
 *
 * Changes from libplacebo's src/dither.c: the matrices are written as integer
 * ranks (k) instead of floats (k / size^2); ties are broken with a fixed
 * linear congruential generator instead of rand(), so the matrix is the same
 * on every run and every platform with the same libm; the work arrays are
 * sized for the requested matrix, not the largest one.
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

#include "libavutil/error.h"
#include "libavutil/mem.h"

#include "dither_noise.h"

typedef uint32_t index_t;

typedef struct NoiseContext {
    unsigned sizeb, size, size2;
    unsigned gauss_radius;
    unsigned gauss_middle;
    uint64_t *gauss;
    index_t  *randomat;
    uint8_t  *calcmat;
    uint64_t *gaussmat;
    index_t  *unimat;
    uint32_t  seed;
} NoiseContext;

#define WRAP_SIZE2(k, x) ((index_t)((index_t)(x) & ((k)->size2 - 1)))
#define XY(k, x, y)      ((index_t)(((x) | ((y) << (k)->sizeb))))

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

static void setbit(NoiseContext *k, index_t c)
{
    uint64_t *m, *me, *g, *ge;

    if (k->calcmat[c])
        return;
    k->calcmat[c] = 1;
    m  = k->gaussmat;
    me = k->gaussmat + k->size2;
    g  = k->gauss + WRAP_SIZE2(k, k->gauss_middle + k->size2 - c);
    ge = k->gauss + k->size2;
    while (g < ge)
        *m++ += *g++;
    g = k->gauss;
    while (m < me)
        *m++ += *g++;
}

static index_t getmin(NoiseContext *k)
{
    uint64_t min = UINT64_MAX;
    index_t resnum = 0;

    for (index_t c = 0; c < k->size2; c++) {
        uint64_t total;
        if (k->calcmat[c])
            continue;
        total = k->gaussmat[c];
        if (total <= min) {
            if (total != min) {
                min = total;
                resnum = 0;
            }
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
    int ret = 0;

    if (sizeb < 1 || sizeb > FF_DITHER_MAX_SIZEB)
        return AVERROR(EINVAL);

    k.sizeb = sizeb;
    k.size  = 1u << sizeb;
    k.size2 = k.size * k.size;
    k.seed  = 1;
    k.gauss    = av_malloc_array(k.size2, sizeof(*k.gauss));
    k.gaussmat = av_calloc(k.size2, sizeof(*k.gaussmat));
    k.randomat = av_malloc_array(k.size2, sizeof(*k.randomat));
    k.calcmat  = av_calloc(k.size2, sizeof(*k.calcmat));
    k.unimat   = av_malloc_array(k.size2, sizeof(*k.unimat));
    if (!k.gauss || !k.gaussmat || !k.randomat || !k.calcmat || !k.unimat) {
        ret = AVERROR(ENOMEM);
        goto end;
    }

    makegauss(&k);
    for (index_t c = 0; c < k.size2; c++) {
        index_t r = getmin(&k);
        setbit(&k, r);
        k.unimat[r] = c;
    }
    for (index_t y = 0; y < k.size; y++)
        for (index_t x = 0; x < k.size; x++)
            out[x + y * k.size] = k.unimat[XY(&k, x, y)];

end:
    av_freep(&k.gauss);
    av_freep(&k.gaussmat);
    av_freep(&k.randomat);
    av_freep(&k.calcmat);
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

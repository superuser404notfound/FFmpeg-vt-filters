/*
 * Dither matrices: blue noise and ordered (Bayer).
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

#ifndef AVFILTER_DITHER_NOISE_H
#define AVFILTER_DITHER_NOISE_H

#include <stdint.h>

/* Largest matrix: 256x256, as in libplacebo (lut_size 8). */
#define FF_DITHER_MAX_SIZEB 8

/*
 * Fill out[y * size + x] (size = 1 << sizeb, 1 <= sizeb <= 8) with a blue noise
 * dither matrix: a permutation of 0 .. size * size - 1, where entry k stands
 * for a threshold of k / (size * size).
 *
 * The matrix is the same for every call with the same sizeb (a fixed
 * pseudo-random seed breaks ties), so a GPU filter and a CPU reference built
 * from it agree. Generation takes about size^4 steps: on an M1 Max, 3 ms for
 * 64x64, 70 ms for 128x128 and 1.1 s for 256x256.
 *
 * Returns 0, or AVERROR(ENOMEM).
 */
int ff_dither_blue_noise(uint16_t *out, int sizeb);

/* The same for an ordered (Bayer) matrix. */
void ff_dither_bayer(uint16_t *out, int sizeb);

/*
 * libplacebo's fixed ordered matrix (PL_DITHER_ORDERED_FIXED), which its
 * shader computes with bit math, as a 16x16 table of ranks 0 to 255.
 */
void ff_dither_ordered_fixed(uint16_t *out);

#endif /* AVFILTER_DITHER_NOISE_H */

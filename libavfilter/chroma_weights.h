/*
 * Copyright (c) 2026 Michael Connelly
 *
 * Chroma upsampling weights for 4:2:0 to 4:4:4, from libplacebo's filter
 * definitions.
 *
 * The filter functions, the filter configurations (lanczos,
 * ewa_lanczossharp, ...) and the radius cut-off search are ported from
 * libplacebo src/filters.c (by Niklas Haas and the libplacebo contributors,
 * LGPL-2.1-or-later; checked against libplacebo 7.387.0),
 * which in turn derives part of its filter code, via mpv, from Glumpy
 * (Nicolas P. Rougier, BSD). The tap placement, weight normalisation and
 * anti-ringing follow libplacebo src/shaders/sampling.c
 * (pl_shader_sample_ortho2, pl_shader_sample_polar). The blur constants of
 * the sharpened EWA filters are Nicolas Robidoux's, as noted in libplacebo.
 *
 * Changes from libplacebo: weights are computed exactly, per output phase,
 * instead of through a 256-entry lookup texture; only exact 2x upsampling
 * (4:2:0 and 4:2:2 chroma to full size) is handled.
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

#ifndef AVFILTER_CHROMA_WEIGHTS_H
#define AVFILTER_CHROMA_WEIGHTS_H

/* Largest supported filter bound, in chroma samples. The tap grid of one
 * output sample is 2 * bound on a side. 5 covers every libplacebo scaler
 * used here (ewa_lanczos4sharpest has a radius of 4.24). */
#define CHROMA_MAX_BOUND 5
#define CHROMA_MAX_TAPS  (2 * CHROMA_MAX_BOUND)

enum ChromaFilterId {
    CHROMA_FILTER_NEAREST,
    CHROMA_FILTER_BILINEAR,
    CHROMA_FILTER_HERMITE,
    CHROMA_FILTER_CATMULL_ROM,
    CHROMA_FILTER_MITCHELL,
    CHROMA_FILTER_SPLINE16,
    CHROMA_FILTER_SPLINE36,
    CHROMA_FILTER_SPLINE64,
    CHROMA_FILTER_LANCZOS,
    CHROMA_FILTER_EWA_LANCZOS,
    CHROMA_FILTER_EWA_LANCZOSSHARP,
    CHROMA_FILTER_EWA_LANCZOS4SHARPEST,
    CHROMA_FILTER_NB,
};

typedef struct ChromaFilterInfo {
    const char *name;
    int polar;
    double radius;      /* the libplacebo bound (radius * blur), in samples */
    double cutoff_radius; /* where the weights are cut off (polar only) */
    double zero_radius; /* first zero crossing, used by anti-ringing */
    float default_antiring; /* the filter's own antiring (lanczos4sharpest) */
} ChromaFilterInfo;

/*
 * The weights of one axis (separable filters) or of the 2D grid (polar
 * filters), for the two output phases of a 2x upsample.
 *
 * For output sample x on an axis, phase p = x & 1, and the first tap reads
 * chroma sample (x >> 1) + start[p]. Separable filters have taps[p][0..n-1].
 * Polar filters have, per phase pair (px, py), a grid of n x n weights,
 * row-major, with weight 0 where libplacebo skips the sample.
 *
 * ar_mask marks the taps that take part in anti-ringing: the two centre taps
 * of a separable axis, or the samples inside the first zero crossing of a
 * polar filter.
 */
typedef struct ChromaWeights {
    int filter;
    int polar;
    int n;                 /* taps per axis, 2 * bound */
    int xstart[2], ystart[2];
    double xfrac[2], yfrac[2];
    double wx[2][CHROMA_MAX_TAPS], wy[2][CHROMA_MAX_TAPS];
    double wp[4][CHROMA_MAX_TAPS * CHROMA_MAX_TAPS]; /* index py * 2 + px */
    unsigned char arx[2][CHROMA_MAX_TAPS], ary[2][CHROMA_MAX_TAPS];
    unsigned char arp[4][CHROMA_MAX_TAPS * CHROMA_MAX_TAPS];
    float antiring;        /* effective strength, 0 = off */
} ChromaWeights;

const ChromaFilterInfo *ff_chroma_filter_info(int filter);

/* Look a filter up by its libplacebo name; returns -1 if unknown. */
int ff_chroma_filter_from_name(const char *name);

/* One sample of the filter at distance x, as pl_filter_sample(). */
double ff_chroma_filter_sample(int filter, double x);

/*
 * Compute the weights for chroma sited at (xpos, ypos), in the 1/256 luma
 * sample units of av_chroma_location_enum_to_pos(). sub_x / sub_y are the
 * log2 subsampling of each axis (0 or 1); an axis with 0 is a copy.
 * antiring < 0 means "the filter's own default".
 * Returns 0, or a negative AVERROR code.
 */
int ff_chroma_weights_init(ChromaWeights *w, int filter, int xpos, int ypos,
                           int sub_x, int sub_y, float antiring);

/*
 * What the Metal kernel takes (vf_chroma444_videotoolbox.metal). Kept here so the
 * filter and its test program fill it the same way.
 * Must match struct ChromaParams in the kernel.
 */
typedef struct ChromaKernelParams {
    unsigned int csize[2];
    unsigned int lsize[2];
    float in_scale;
    float in_unshift;
    float out_mul;
    float depth_mul;
    float out_max;
    float norm;
    float antiring;
    int   xstart0;
    int   ystart0;
    int   xoff1;
    int   yoff1;
} ChromaKernelParams;

/* Floats in the kernel's weight array, at most (setBytes allows 4 KiB). */
#define CHROMA_PACK_MAX (8 * CHROMA_MAX_TAPS * CHROMA_MAX_TAPS)

/* Pack the weights in the kernel's layout; returns the number of floats. */
int ff_chroma_weights_pack(const ChromaWeights *w, float *dst);

/*
 * Fill the kernel parameters for a chroma plane of cw x ch and an output of
 * lw x lh. Input and output samples are `depth` bits, `shift` bits above bit
 * 0 of a container of `bytes` bytes (as AVComponentDescriptor).
 */
void ff_chroma_kernel_params(ChromaKernelParams *k, const ChromaWeights *w,
                             int cw, int ch, int lw, int lh,
                             int in_depth, int in_shift, int in_bytes,
                             int out_depth, int out_shift, int out_bytes);

#endif /* AVFILTER_CHROMA_WEIGHTS_H */

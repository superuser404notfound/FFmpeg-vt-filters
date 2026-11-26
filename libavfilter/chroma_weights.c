/*
 * Copyright (c) 2026 Michael Connelly
 *
 * Chroma upsampling weights for 4:2:0 to 4:4:4, from libplacebo's filter
 * definitions. See chroma_weights.h for the origin of the code.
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

#include <errno.h>
#include <math.h>
#include <string.h>

#include "chroma_weights.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef CHROMA_WEIGHTS_STANDALONE
#define AVERROR(e) (-(e))
#else
#include "libavutil/error.h"
#endif

/* Filter functions, as in libplacebo src/filters.c. */

typedef double (*weight_fn)(double radius, const double *params, double x);

static double fn_box(double r, const double *p, double x)
{
    return 1.0;
}

static double fn_triangle(double r, const double *p, double x)
{
    return 1.0 - x / r;
}

static double fn_cubic(double r, const double *p, double x)
{
    const double b = p[0], c = p[1];
    double p0 = 6.0 - 2.0 * b,
           p2 = -18.0 + 12.0 * b + 6.0 * c,
           p3 = 12.0 - 9.0 * b - 6.0 * c,
           q0 = 8.0 * b + 24.0 * c,
           q1 = -12.0 * b - 48.0 * c,
           q2 = 6.0 * b + 30.0 * c,
           q3 = -b - 6.0 * c;

    if (x < 1.0)
        return (p0 + x * x * (p2 + x * p3)) / p0;
    return (q0 + x * (q1 + x * (q2 + x * q3))) / p0;
}

static double fn_spline16(double r, const double *p, double x)
{
    if (x < 1.0)
        return ((x - 9.0/5.0 ) * x - 1.0/5.0 ) * x + 1.0;
    return ((-1.0/3.0 * (x-1) + 4.0/5.0) * (x-1) - 7.0/15.0 ) * (x-1);
}

static double fn_spline36(double r, const double *p, double x)
{
    if (x < 1.0)
        return ((13.0/11.0 * x - 453.0/209.0) * x - 3.0/209.0) * x + 1.0;
    if (x < 2.0)
        return ((-6.0/11.0 * (x-1) + 270.0/209.0) * (x-1) - 156.0/ 209.0) * (x-1);
    return ((1.0/11.0 * (x-2) - 45.0/209.0) * (x-2) +  26.0/209.0) * (x-2);
}

static double fn_spline64(double r, const double *p, double x)
{
    if (x < 1.0)
        return ((49.0/41.0 * x - 6387.0/2911.0) * x - 3.0/2911.0) * x + 1.0;
    if (x < 2.0)
        return ((-24.0/41.0 * (x-1) + 4032.0/2911.0) * (x-1) - 2328.0/2911.0) * (x-1);
    if (x < 3.0)
        return ((6.0/41.0 * (x-2) - 1008.0/2911.0) * (x-2) + 582.0/2911.0) * (x-2);
    return ((-1.0/41.0 * (x-3) + 168.0/2911.0) * (x-3) - 97.0/2911.0) * (x-3);
}

static double fn_sinc(double r, const double *p, double x)
{
    if (x < 1e-8)
        return 1.0;
    x *= M_PI;
    return sin(x) / x;
}

static double fn_jinc(double r, const double *p, double x)
{
    if (x < 1e-8)
        return 1.0;
    x *= M_PI;
    return 2.0 * j1(x) / x;
}

/* radius and params are floats, as in struct pl_filter_function. */
typedef struct FilterFunction {
    weight_fn weight;
    float radius;
    int resizable;
    float params[2];
} FilterFunction;

static const FilterFunction F_BOX      = { fn_box,      1.0, 1 };
static const FilterFunction F_TRIANGLE = { fn_triangle, 1.0, 1 };
static const FilterFunction F_HERMITE  = { fn_cubic,    1.0, 0, { 0.0, 0.0 } };
static const FilterFunction F_CUBIC    = { fn_cubic,    2.0, 0, { 1.0, 0.0 } };
static const FilterFunction F_SPLINE16 = { fn_spline16, 2.0, 0 };
static const FilterFunction F_SPLINE36 = { fn_spline36, 3.0, 0 };
static const FilterFunction F_SPLINE64 = { fn_spline64, 4.0, 0 };
static const FilterFunction F_SINC     = { fn_sinc,     1.0, 1 };
static const FilterFunction F_JINC     = { fn_jinc,     1.2196698912665045, 1 };

#define JINC_ZERO3 3.2383154841662362076499
#define JINC_ZERO4 4.2410628637960698819573

/* Filter configurations, as in libplacebo src/filters.c. */
/* radius, blur and params are floats, as in struct pl_filter_config. */
typedef struct FilterConfig {
    const char *name;
    const FilterFunction *kernel, *window;
    float radius, blur;
    float params[2];
    int tunable;
    int polar;
    float antiring;
} FilterConfig;

static const FilterConfig configs[CHROMA_FILTER_NB] = {
    [CHROMA_FILTER_NEAREST]     = { "nearest",     &F_BOX,      NULL, 0.5 },
    [CHROMA_FILTER_BILINEAR]    = { "bilinear",    &F_TRIANGLE },
    [CHROMA_FILTER_HERMITE]     = { "hermite",     &F_HERMITE },
    [CHROMA_FILTER_CATMULL_ROM] = { "catmull_rom", &F_CUBIC,    NULL, 0, 0, { 0.0, 0.5 }, 1 },
    [CHROMA_FILTER_MITCHELL]    = { "mitchell",    &F_CUBIC,    NULL, 0, 0, { 1/3.0, 1/3.0 }, 1 },
    [CHROMA_FILTER_SPLINE16]    = { "spline16",    &F_SPLINE16 },
    [CHROMA_FILTER_SPLINE36]    = { "spline36",    &F_SPLINE36 },
    [CHROMA_FILTER_SPLINE64]    = { "spline64",    &F_SPLINE64 },
    [CHROMA_FILTER_LANCZOS]     = { "lanczos",     &F_SINC,     &F_SINC, 3.0 },
    [CHROMA_FILTER_EWA_LANCZOS] = { "ewa_lanczos", &F_JINC,     &F_JINC, JINC_ZERO3,
                                    0, { 0 }, 0, 1 },
    [CHROMA_FILTER_EWA_LANCZOSSHARP] = {
        "ewa_lanczossharp", &F_JINC, &F_JINC, JINC_ZERO3,
        0.98125058372237073562493, { 0 }, 0, 1 },
    [CHROMA_FILTER_EWA_LANCZOS4SHARPEST] = {
        "ewa_lanczos4sharpest", &F_JINC, &F_JINC, JINC_ZERO4,
        0.88451209326050047745788, { 0 }, 0, 1, 0.8f },
};

/* pl_filter_radius_bound(): libplacebo keeps it in a float. */
static float radius_bound(const FilterConfig *c, float blur)
{
    const float r = c->radius && c->kernel->resizable ? c->radius : c->kernel->radius;
    return blur > 0.0 ? r * blur : r;
}

/*
 * pl_filter_sample(). `blur` is the effective blur: libplacebo's samplers
 * replace an unset blur with 1.0 (times the downscaling factor, which is 1
 * when upscaling), so a filter without its own blur samples with blur 1.
 */
static double filter_sample(const FilterConfig *c, float blur, double x)
{
    const float radius = radius_bound(c, blur);
    const double kp[2] = { c->tunable ? c->params[0] : c->kernel->params[0],
                           c->tunable ? c->params[1] : c->kernel->params[1] };
    double kx, k;

    x = fabs(x);
    if (x > radius)
        return 0.0;

    kx = x;
    if (blur > 0.0)
        kx /= blur;

    k = c->kernel->weight(radius, kp, kx);
    if (c->window) {
        double wx = x / radius * c->window->radius;
        const double wp[2] = { c->window->params[0], c->window->params[1] };
        k *= c->window->weight(c->window->radius, wp, wx);
    }
    return k;
}

/* filter_cutoffs(), including its float stepping, so the polar radius and
 * the anti-ringing radius come out as libplacebo's do. */
static void filter_cutoffs(const FilterConfig *c, float blur, float cutoff,
                           float *out_radius, float *out_radius_zero)
{
    const float bound = radius_bound(c, blur);
    float prev = 0.0, fprev = filter_sample(c, blur, prev);
    int found_root = 0;
    const float step = 1e-2f;

    for (float x = 0.0; x < bound + step; x += step) {
        float fx = filter_sample(c, blur, x);
        if ((fprev > cutoff && fx <= cutoff) || (fprev < -cutoff && fx >= -cutoff)) {
            float root = x - fx * (x - prev) / (fx - fprev);
            root = fminf(root, bound);
            *out_radius = root;
            if (!found_root)
                *out_radius_zero = root;
            found_root = 1;
        }
        prev = x;
        fprev = fx;
    }

    if (!found_root)
        *out_radius_zero = *out_radius = bound;
}

static float effective_blur(const FilterConfig *c)
{
    return c->blur > 0.0f ? c->blur : 1.0f;
}

const ChromaFilterInfo *ff_chroma_filter_info(int filter)
{
    static ChromaFilterInfo info[CHROMA_FILTER_NB];
    static int done[CHROMA_FILTER_NB];
    const FilterConfig *c;
    float r, rz;

    if (filter < 0 || filter >= CHROMA_FILTER_NB)
        return NULL;
    if (done[filter])
        return &info[filter];

    c = &configs[filter];
    filter_cutoffs(c, effective_blur(c), c->polar ? 1e-3f : 0.0f, &r, &rz);
    info[filter] = (ChromaFilterInfo) {
        .name             = c->name,
        .polar            = c->polar,
        .radius           = radius_bound(c, effective_blur(c)),
        .cutoff_radius    = r,
        .zero_radius      = rz,
        .default_antiring = c->antiring,
    };
    done[filter] = 1;
    return &info[filter];
}

int ff_chroma_filter_from_name(const char *name)
{
    for (int i = 0; i < CHROMA_FILTER_NB; i++)
        if (name && !strcmp(name, configs[i].name))
            return i;
    return -1;
}

double ff_chroma_filter_sample(int filter, double x)
{
    const FilterConfig *c = &configs[filter];
    return filter_sample(c, effective_blur(c), x);
}

/*
 * Phase of output sample p (0 or 1) on an axis whose chroma sits at `pos`
 * (1/256 luma units). Output luma sample x = 2 i + p reads the chroma plane
 * at t = (x - pos / 256) / 2, in chroma samples, integers at sample centres.
 * base is floor(t) - i, frac is t - floor(t), as libplacebo's fcoord.
 */
static void axis_phase(int pos, int p, int *base, double *frac)
{
    double t = (p - pos / 256.0) / 2.0;
    double b = floor(t);
    *base = (int)b;
    *frac = t - b;
}

int ff_chroma_weights_init(ChromaWeights *w, int filter, int xpos, int ypos,
                           int sub_x, int sub_y, float antiring)
{
    const FilterConfig *c;
    const ChromaFilterInfo *info = ff_chroma_filter_info(filter);
    float blur;
    int bound, n;

    if (!info)
        return AVERROR(EINVAL);
    if (sub_x < 0 || sub_x > 1 || sub_y < 0 || sub_y > 1)
        return AVERROR(EINVAL);

    c = &configs[filter];
    blur = effective_blur(c);
    memset(w, 0, sizeof(*w));
    w->filter = filter;
    w->polar  = c->polar;

    /* libplacebo uses the filter's own anti-ringing when it has one, and the
     * caller's strength otherwise (pl_shader_sample_*: PL_DEF). */
    w->antiring = c->antiring > 0 ? c->antiring : (antiring < 0 ? 0 : antiring);

    bound = (int)ceilf(c->polar ? (float)info->cutoff_radius : (float)info->cutoff_radius);
    if (filter == CHROMA_FILTER_NEAREST)
        bound = 1;
    if (bound < 1 || bound > CHROMA_MAX_BOUND)
        return AVERROR(EINVAL);
    n = 2 * bound;
    w->n = n;

    for (int p = 0; p < 2; p++) {
        int bx = 0, by = 0;
        double fx = 0.0, fy = 0.0;
        if (sub_x)
            axis_phase(xpos, p, &bx, &fx);
        else if (p)
            bx = 1; /* an unsubsampled axis: output x reads chroma x */
        if (sub_y)
            axis_phase(ypos, p, &by, &fy);
        else if (p)
            by = 1;
        w->xstart[p] = bx + 1 - bound;
        w->ystart[p] = by + 1 - bound;
        w->xfrac[p]  = fx;
        w->yfrac[p]  = fy;
    }

    if (filter == CHROMA_FILTER_NEAREST) {
        /* GPU nearest sampling: the texel holding t + 0.5, i.e. floor(t + 0.5). */
        for (int p = 0; p < 2; p++) {
            w->wx[p][w->xfrac[p] >= 0.5 ? 1 : 0] = 1.0;
            w->wy[p][w->yfrac[p] >= 0.5 ? 1 : 0] = 1.0;
        }
        w->antiring = 0;
        return 0;
    }

    if (!c->polar) {
        /* pl_shader_sample_ortho2 / compute_row(): tap m sits at distance
         * m - (n / 2 - 1) - frac from the sampled point. An axis that is not
         * scaled is not filtered at all (libplacebo runs a single pass). */
        int use_linear = info->cutoff_radius == info->zero_radius;
        for (int p = 0; p < 2; p++) {
            for (int axis = 0; axis < 2; axis++) {
                double *row = axis ? w->wy[p] : w->wx[p];
                unsigned char *ar = axis ? w->ary[p] : w->arx[p];
                double frac = axis ? w->yfrac[p] : w->xfrac[p];
                int scaled = axis ? sub_y : sub_x;
                double sum = 0.0;
                if (!scaled) {
                    row[n / 2 - 1] = 1.0;
                    continue;
                }
                for (int m = 0; m < n; m++) {
                    row[m] = filter_sample(c, blur, m - (n / 2 - 1) - frac);
                    sum += row[m];
                }
                if (!(sum > 0))
                    return AVERROR(EINVAL);
                for (int m = 0; m < n; m++)
                    row[m] /= sum;
                if (w->antiring > 0 && !use_linear) {
                    ar[n / 2 - 1] = 1;
                    ar[n / 2]     = 1;
                }
            }
        }
        if (use_linear)
            w->antiring = 0; /* no negative lobes: libplacebo skips it */
        return 0;
    }

    /* pl_shader_sample_polar(): sample (x, y) of the grid, x and y from
     * 1 - bound to bound, sits at distance |(x, y) - fcoord|. Samples at or
     * beyond the cut-off radius are skipped, and the weights are divided by
     * their sum. Anti-ringing uses the samples within the first zero. */
    for (int py = 0; py < 2; py++) {
        for (int px = 0; px < 2; px++) {
            double *grid = w->wp[py * 2 + px];
            unsigned char *ar = w->arp[py * 2 + px];
            double sum = 0.0;
            for (int gy = 0; gy < n; gy++) {
                for (int gx = 0; gx < n; gx++) {
                    double dx = gx + 1 - bound - w->xfrac[px];
                    double dy = gy + 1 - bound - w->yfrac[py];
                    double d = sqrt(dx * dx + dy * dy);
                    double v = 0.0;
                    if (d < info->cutoff_radius)
                        v = filter_sample(c, blur, d);
                    grid[gy * n + gx] = v;
                    sum += v;
                    if (w->antiring > 0 && v != 0.0 && d <= info->zero_radius)
                        ar[gy * n + gx] = 1;
                }
            }
            if (!(sum > 0))
                return AVERROR(EINVAL);
            for (int i = 0; i < n * n; i++)
                grid[i] /= sum;
        }
    }
    return 0;
}

int ff_chroma_weights_pack(const ChromaWeights *w, float *dst)
{
    const int n = w->n;
    int k = 0;

    if (w->polar) {
        for (int q = 0; q < 4; q++)
            for (int i = 0; i < n * n; i++)
                dst[k++] = w->wp[q][i];
        for (int q = 0; q < 4; q++)
            for (int i = 0; i < n * n; i++)
                dst[k++] = w->arp[q][i];
    } else {
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < n; i++)
                dst[k++] = w->wx[p][i];
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < n; i++)
                dst[k++] = w->wy[p][i];
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < n; i++)
                dst[k++] = w->arx[p][i];
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < n; i++)
                dst[k++] = w->ary[p][i];
    }
    return k;
}

void ff_chroma_kernel_params(ChromaKernelParams *k, const ChromaWeights *w,
                             int cw, int ch, int lw, int lh,
                             int in_depth, int in_shift, int in_bytes,
                             int out_depth, int out_shift, int out_bytes)
{
    memset(k, 0, sizeof(*k));
    k->csize[0]   = cw;
    k->csize[1]   = ch;
    k->lsize[0]   = lw;
    k->lsize[1]   = lh;
    k->in_scale   = in_bytes == 1 ? 255.0f : 65535.0f;
    k->in_unshift = 1.0f / (float)(1 << in_shift);
    k->out_mul    = (float)(1 << out_shift) / (out_bytes == 1 ? 255.0f : 65535.0f);
    k->depth_mul  = ldexpf(1.0f, out_depth - in_depth);
    k->out_max    = (float)((1 << out_depth) - 1);
    k->norm       = 1.0f / (float)((1 << in_depth) - 1);
    k->antiring   = w->antiring;
    k->xstart0    = w->xstart[0];
    k->ystart0    = w->ystart[0];
    k->xoff1      = w->xstart[1] - w->xstart[0];
    k->yoff1      = w->ystart[1] - w->ystart[0];
}

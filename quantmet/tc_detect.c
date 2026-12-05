/* Fused TC-candidate detection kernel.
 *
 * Replaces three chained scipy passes (minimum_filter 9x9 + two uniform_filter
 * box means for the ring test) with one pass over the grid using a
 * summed-area table for O(1) box sums, restricted to the tracking latitude
 * band, with longitude wrap via ghost columns. ~10x the throughput of the
 * scipy path on a 721x1440 field.
 *
 * Missing values: the table sums the finite pressures only (a non-finite cell adds 0) and a second table counts the
 * non-finite cells, so a NaN only affects the boxes that contain it. A running sum of the raw field carries one NaN
 * into every box with a corner after it in both row and column, which voided candidates far from the masked cell.
 *
 * Build (done automatically by tc_detect.py into a per-user cache dir):
 *   cc -O3 -shared -fPIC -o tc_detect.so tc_detect.c
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

/* candidates written as rows of (iy, ix, pmin, depth, wmax) */
int detect_step(const float *msl, const float *wind,
                int nlat, int nlon,
                int iy0, int iy1,          /* latitude-band row range [iy0, iy1) */
                float p_track,             /* candidate ceiling, hPa            */
                int min_py, int min_px,    /* local-min half-window, rows / cols (4 -> 9x9) */
                int ring_py, int ring_px,  /* ring half-width in rows / cols (20 -> ~5 deg) */
                float depth_min,           /* ring-mean minus centre, hPa       */
                int wind_py, int wind_px,  /* wind search half-window, rows / cols */
                int *out_iy, int *out_ix,
                float *out_p, float *out_depth, float *out_w,
                int max_out)
{
    const int pad = ring_px + 1;
    const int wlon = nlon + 2 * pad;              /* ghost columns for wrap */

    /* summed-area tables over the padded field, (nlat+1) x (wlon+1): sat sums the finite pressures, nat counts the
     * non-finite cells */
    const size_t W = (size_t)wlon + 1;
    double *sat = (double *)malloc((size_t)(nlat + 1) * W * sizeof(double));
    int *nat = (int *)malloc((size_t)(nlat + 1) * W * sizeof(int));
    if (!sat || !nat) {
        free(sat);
        free(nat);
        return -1;
    }
    for (size_t j = 0; j < W; j++) {
        sat[j] = 0.0;
        nat[j] = 0;
    }
    for (int i = 0; i < nlat; i++) {
        double rowsum = 0.0;
        int rowbad = 0;
        double *row = sat + (size_t)(i + 1) * W;
        const double *prev = sat + (size_t)i * W;
        int *nrow = nat + (size_t)(i + 1) * W;
        const int *nprev = nat + (size_t)i * W;
        row[0] = 0.0;
        nrow[0] = 0;
        for (int j = 0; j < wlon; j++) {
            int src = (j - pad + nlon) % nlon;    /* wrapped source column */
            const float v = msl[(size_t)i * nlon + src];
            if (isfinite(v)) rowsum += (double)v;
            else rowbad++;
            row[j + 1] = prev[j + 1] + rowsum;
            nrow[j + 1] = nprev[j + 1] + rowbad;
        }
    }
#define BOXSUM(t, i0, i1, j0, j1) /* rows [i0,i1) cols [j0,j1) in padded space */ \
    ((t)[(size_t)(i1) * W + (j1)] - (t)[(size_t)(i0) * W + (j1)]                  \
     - (t)[(size_t)(i1) * W + (j0)] + (t)[(size_t)(i0) * W + (j0)])

    int n = 0;
    for (int i = iy0; i < iy1 && n < max_out; i++) {
        const float *rowp = msl + (size_t)i * nlon;
        for (int j = 0; j < nlon && n < max_out; j++) {    /* the cap is checked per cell: out_* hold max_out rows */
            const float c = rowp[j];
            if (!(c < p_track)) continue;     /* also rejects NaN (every comparison with it is false) */

            /* local minimum over the (2*min_py+1) x (2*min_px+1) neighbourhood: no neighbour LOWER (a tie
             * with a neighbour still counts, so a flat-bottomed low can give adjacent candidates) */
            int is_min = 1;
            for (int di = -min_py; di <= min_py && is_min; di++) {
                int ii = i + di;
                if (ii < 0 || ii >= nlat) continue;
                const float *r2 = msl + (size_t)ii * nlon;
                for (int dj = -min_px; dj <= min_px; dj++) {
                    if (di == 0 && dj == 0) continue;
                    int jj = j + dj;
                    jj = (jj + nlon) % nlon;
                    if (r2[jj] < c) { is_min = 0; break; }
                }
            }
            if (!is_min) continue;

            /* ring depth: mean over the annulus between the outer box (2*ring+1 per side) and the inner box
             * (2*(ring/2)+1 per side), both centred on (i, j), via the SAT. Source column j sits at padded
             * column j + pad = j + ring_px + 1 (before 0.3.1 the boxes started at padded column j, i.e. they
             * were centred one column WEST of the candidate).                                             */
            int o0 = i - ring_py, o1 = i + ring_py + 1;
            if (o0 < 0) o0 = 0;
            if (o1 > nlat) o1 = nlat;
            int hy = ring_py / 2, hx = ring_px / 2;
            int in0 = i - hy, in1 = i + hy + 1;
            if (in0 < 0) in0 = 0;
            if (in1 > nlat) in1 = nlat;
            int jo0 = j + 1, jo1 = j + 2 * ring_px + 2;              /* padded cols: source j-ring_px..j+ring_px */
            int ji0 = j + 1 + ring_px - hx, ji1 = j + ring_px + hx + 2;   /* source j-hx..j+hx */
            if (BOXSUM(nat, o0, o1, jo0, jo1) - BOXSUM(nat, in0, in1, ji0, ji1) > 0)
                continue;                            /* a non-finite cell in the annulus voids the candidate */
            double outer = BOXSUM(sat, o0, o1, jo0, jo1);
            double inner = BOXSUM(sat, in0, in1, ji0, ji1);
            double n_out = (double)(o1 - o0) * (jo1 - jo0);
            double n_in = (double)(in1 - in0) * (ji1 - ji0);
            double ring = (outer - inner) / (n_out - n_in);
            float depth = (float)(ring - c);
            if (!(depth >= depth_min)) continue;

            /* peak wind near the centre (few candidates -> direct scan) */
            float wmax = 0.0f;
            int w0 = i - wind_py, w1 = i + wind_py + 1;
            if (w0 < 0) w0 = 0;
            if (w1 > nlat) w1 = nlat;
            for (int ii = w0; ii < w1; ii++) {
                const float *wr = wind + (size_t)ii * nlon;
                for (int dj = -wind_px; dj <= wind_px; dj++) {
                    int jj = (j + dj + nlon) % nlon;
                    if (wr[jj] > wmax) wmax = wr[jj];
                }
            }

            out_iy[n] = i; out_ix[n] = j;
            out_p[n] = c; out_depth[n] = depth; out_w[n] = wmax;
            n++;
        }
    }
    free(sat);
    free(nat);
    return n;
}

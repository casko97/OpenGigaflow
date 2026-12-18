#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>
#define INV -9000.0f
#define F 8 /* x y z cos sin len wid  v(signed along heading) */
typedef struct {
    float x, y, z, c, s, hl, hw, v, w, r;
} Box;
static void corners(const Box *b, float o[4][2]) {
    static const float sx[4] = {1, 1, -1, -1}, sy[4] = {1, -1, -1, 1};
    for (int k = 0; k < 4; k++) {
        float a = sx[k] * b->hl, e = sy[k] * b->hw;
        o[k][0] = b->x + a * b->c - e * b->s;
        o[k][1] = b->y + a * b->s + e * b->c;
    }
}
/* current definition; flags switch parts off. returns ttc, writes dtc */
static float cur_ttc(const Box *e, const Box *o, float *dtc) {
    *dtc = 50;
    float dx = o->x - e->x, dy = o->y - e->y, d = sqrtf(dx * dx + dy * dy);
    if (d <= 1e-6f || d >= 50) {
        return 5;
    }
    float f = (dx * e->c + dy * e->s) / d, h = e->c * o->c + e->s * o->s;
    if (f < -.9f || h <= -.9f) {
        return 5;
    }
    float A[4][2], B[4][2];
    corners(e, A);
    corners(o, B);
    float m = 2500;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float a = A[i][0] - B[j][0], b = A[i][1] - B[j][1];
            m = fminf(m, a * a + b * b);
        }
    }
    float g = sqrtf(m);
    *dtc = g;
    float rvx = o->v * o->c - e->v * e->c, rvy = o->v * o->s - e->v * e->s, cl = fmaxf(0, -(dx * rvx + dy * rvy) / d);
    if (g <= 1e-4f) {
        return 0;
    }
    if (cl <= 1e-4f) {
        return 5;
    }
    return fminf(5, g / cl);
}
/* exact constant-velocity contact time of the two boxes (swept SAT), boxes grown by margin in total */
static float sat_ttc(const Box *e, const Box *o, float mlon, float mlat, float T) {
    float dx = o->x - e->x, dy = o->y - e->y, vx = o->v * o->c - e->v * e->c, vy = o->v * o->s - e->v * e->s;
    float C = fabsf(e->c * o->c + e->s * o->s), S = fabsf(e->c * o->s - e->s * o->c), t0 = 0, t1 = T;
    float el = e->hl + mlon, ew = e->hw + mlat;
    const float ax[4][2] = {{e->c, e->s}, {-e->s, e->c}, {o->c, o->s}, {-o->s, o->c}};
    const float r[4]
        = {el + o->hl * C + o->hw * S, ew + o->hl * S + o->hw * C, o->hl + el * C + ew * S, o->hw + el * S + ew * C};
    for (int k = 0; k < 4; k++) {
        float s = dx * ax[k][0] + dy * ax[k][1], u = vx * ax[k][0] + vy * ax[k][1];
        if (u < 0) {
            s = -s;
            u = -u;
        } /* s increases */
        if (u < 1e-4f) {
            if (fabsf(s) > r[k]) {
                return 5;
            }
            continue;
        }
        float a = (-r[k] - s) / u, b = (r[k] - s) / u;
        if (a > t0) {
            t0 = a;
        }
        if (b < t1) {
            t1 = b;
        }
        if (t0 > t1) {
            return 5;
        }
    }
    return t0;
}
static float sat_gap(const Box *e, const Box *o) {
    float dx = o->x - e->x, dy = o->y - e->y;
    float C = fabsf(e->c * o->c + e->s * o->s), S = fabsf(e->c * o->s - e->s * o->c);
    float g1 = fabsf(dx * e->c + dy * e->s) - (e->hl + o->hl * C + o->hw * S),
          g2 = fabsf(-dx * e->s + dy * e->c) - (e->hw + o->hl * S + o->hw * C);
    float g3 = fabsf(dx * o->c + dy * o->s) - (o->hl + e->hl * C + e->hw * S),
          g4 = fabsf(-dx * o->s + dy * o->c) - (o->hw + e->hl * S + e->hw * C);
    return fmaxf(0, fmaxf(fmaxf(g1, g2), fmaxf(g3, g4)));
}
/* constant turn rate and speed, sampled every dt */
static void adv(const Box *b, float t, Box *q) {
    *q = *b;
    float th = b->w * t, sh = sinf(th), ch = cosf(th), a, l;
    if (fabsf(b->w) < 1e-3f) {
        a = b->v * t;
        l = 0;
    } else {
        a = b->v / b->w * sh;
        l = b->v / b->w * (1 - ch);
    }
    q->x += a * b->c - l * b->s;
    q->y += a * b->s + l * b->c;
    q->c = b->c * ch - b->s * sh;
    q->s = b->s * ch + b->c * sh;
}
static float ctrv_ttc(const Box *e, const Box *o, float mlon, float mlat, float T, float dt) {
    Box E = *e, O = *o;
    float g;
    E.hl += mlon;
    E.hw += mlat;
    for (float t = 0; t <= T + 1e-4f; t += dt) {
        Box a, b;
        adv(&E, t, &a);
        adv(&O, t, &b);
        g = sat_gap(&a, &b);
        if (g <= 0) {
            return t;
        }
    }
    return 5;
}
static bool near(const Box *e, const Box *o, float T, float extra) {
    float dx = o->x - e->x, dy = o->y - e->y, R = e->r + o->r + extra + (fabsf(e->v) + fabsf(o->v)) * T;
    return dx * dx + dy * dy < R * R;
}
/* out per ego step: [cur_ttc,cur_partner,dtc, gap,gap_partner, cv0,cv0_p, cvm,cvm_p, ct0,ct0_p, ctm,ctm_p,
 * cur_same_level_ttc] */
#define NO 14
void run(const float *st, int T, int N, int NE, float m, float mped, const int *isped, float *out) {
    for (int t = 0; t < T; t++) {
        const float *p = st + (long) t * N * 9;
        Box b[512];
        for (int i = 0; i < N; i++) {
            const float *q = p + i * 9;
            b[i] = (Box) {q[0], q[1], q[2], q[3], q[4], q[5] / 2, q[6] / 2, q[7], q[8], 0};
            b[i].r = sqrtf(b[i].hl * b[i].hl + b[i].hw * b[i].hw);
        }
        for (int i = 0; i < NE; i++) {
            float *o = out + ((long) t * NE + i) * NO;
            for (int k = 0; k < NO; k++) {
                o[k] = -1;
            }
            o[0] = 5;
            o[2] = 50;
            o[3] = 50;
            o[5] = o[7] = o[9] = o[11] = o[13] = 5;
            if (b[i].x < INV) {
                continue;
            }
            for (int j = 0; j < N; j++) {
                if (j == i || b[j].x < INV) {
                    continue;
                }
                bool lvl = fabsf(b[i].z - b[j].z) < 1.7f;
                float d, c = cur_ttc(&b[i], &b[j], &d);
                if (c < o[0]) {
                    o[0] = c;
                    o[1] = j;
                }
                if (d < o[2]) {
                    o[2] = d;
                }
                if (!lvl) {
                    continue;
                }
                if (isped[j] && c < o[13]) {
                    o[13] = c;
                }
                if (near(&b[i], &b[j], 0, 50)) {
                    float g = sat_gap(&b[i], &b[j]);
                    if (g < o[3]) {
                        o[3] = g;
                        o[4] = j;
                    }
                }
                if (!near(&b[i], &b[j], 3, 2 * mped + 2 * m)) {
                    continue;
                }
                float mp = isped[j] ? mped : m;
                c = sat_ttc(&b[i], &b[j], 0, 0, 3);
                if (c < o[5]) {
                    o[5] = c;
                    o[6] = j;
                }
                c = sat_ttc(&b[i], &b[j], m, m, 3);
                if (c < o[7]) {
                    o[7] = c;
                    o[8] = j;
                }
                c = sat_ttc(&b[i], &b[j], mp, mp, 3);
                if (c < o[9]) {
                    o[9] = c;
                    o[10] = j;
                }
                c = ctrv_ttc(&b[i], &b[j], m, m, 3, .1f);
                if (c < o[11]) {
                    o[11] = c;
                    o[12] = j;
                }
            }
        }
    }
}
/* smallest actual gap between ego i and partner j over the next K steps (substeps interpolated) */
void future_gap(const float *st, int T, int N, const int *q, int n, int K, float *out) {
    for (int a = 0; a < n; a++) {
        int t = q[a * 3], i = q[a * 3 + 1], j = q[a * 3 + 2];
        float m = 50;
        for (int k = 0; k <= K && t + k < T; k++) {
            const float *A = st + ((long) (t + k) * N + i) * 9, *B = st + ((long) (t + k) * N + j) * 9;
            if (A[0] < INV || B[0] < INV) {
                break;
            }
            Box x = {A[0], A[1], A[2], A[3], A[4], A[5] / 2, A[6] / 2, A[7], A[8], 0},
                y = {B[0], B[1], B[2], B[3], B[4], B[5] / 2, B[6] / 2, B[7], B[8], 0};
            m = fminf(m, sat_gap(&x, &y));
            if (k < K) {
                for (int s = 1; s < 3; s++) {
                    Box u, w;
                    adv(&x, .1f * s, &u);
                    adv(&y, .1f * s, &w);
                    m = fminf(m, sat_gap(&u, &w));
                }
            }
        }
        out[a] = m;
    }
}
static double now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
/* ns per ego step for each method over one recording */
void bench(const float *st, int T, int N, int NE, float m, double *res) {
    volatile float sink = 0;
    for (int method = 0; method < 4; method++) {
        double s = now();
        for (int t = 0; t < T; t++) {
            const float *p = st + (long) t * N * 9;
            Box b[512];
            for (int i = 0; i < N; i++) {
                const float *q = p + i * 9;
                b[i] = (Box) {q[0], q[1], q[2], q[3], q[4], q[5] / 2, q[6] / 2, q[7], q[8], 0};
                b[i].r = sqrtf(b[i].hl * b[i].hl + b[i].hw * b[i].hw);
            }
            for (int i = 0; i < NE; i++) {
                if (b[i].x < INV) {
                    continue;
                }
                float best = 5, d;
                for (int j = 0; j < N; j++) {
                    if (j == i || b[j].x < INV) {
                        continue;
                    }
                    if (method == 0) {
                        best = fminf(best, cur_ttc(&b[i], &b[j], &d));
                    } else {
                        if (!near(&b[i], &b[j], 3, 2 * m) || fabsf(b[i].z - b[j].z) > 1.7f) {
                            continue;
                        }
                        if (method == 1) {
                            best = fminf(best, sat_ttc(&b[i], &b[j], m, m, 3));
                            best += 1e-9f * sat_gap(&b[i], &b[j]);
                        }
                        if (method == 2) {
                            best = fminf(best, ctrv_ttc(&b[i], &b[j], m, m, 3, .3f));
                        }
                        if (method == 3) {
                            best = fminf(best, ctrv_ttc(&b[i], &b[j], m, m, 3, .1f));
                        }
                    }
                }
                sink += best;
            }
        }
        res[method] = (now() - s) * 1e9 / (T * (double) NE);
    }
}

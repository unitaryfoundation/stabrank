/* SPDX-License-Identifier: MIT
 * Natsuki Yamaguchi (Copull) | https://copull.ai
 * https://github.com/copull-ai/proofs
 *
 * Exact finite checks for four cubic-phase ququints. See proof.md.
 * Digits are little-endian. Codes are base five unless labeled as masks.
 * P is a split prime. A sum of five products of residues fits in int64_t.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { P = 1000000021, N = 3900, AXES = 156, SHOTS = 780, TRIPLES = 4060 };
#define ALL ((UINT32_C(1) << 30) - UINT32_C(1))
#define BIT(j) (UINT32_C(1) << (j))

typedef struct { int a[25]; } Column;
typedef struct { int a[5], b[5]; uint32_t mask; } Triple;
typedef struct { int count, size, pos[125][5], phase[125][5]; } Cut;
typedef struct { int check[6]; unsigned char image[SHOTS]; } Ray;
typedef struct {
    int w[5], one[30][5];
    Triple triples[TRIPLES];
    Cut cuts[SHOTS];
    Column states[N];
    Ray rays[N];
    unsigned char edge[N][N];
    int degree[N], keep[N];
    uint32_t mask[SHOTS];
    int jobs, families, checked, max_pool;
} Work;

static void require(int ok, const char *why)
{
    if (!ok) {
        fprintf(stderr, "Check failed at %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static int mod5(int a) { return (a % 5 + 5) % 5; }
static int mul(int a, int b) { return (int)((int64_t)a * b % P); }

static int power(int a, int e)
{
    int r = 1;
    for (; e; e /= 2, a = mul(a, a))
        if (e % 2) r = mul(r, a);
    return r;
}

static int normalize(int *v, int n)
{
    int j = 0;
    while (j < n && !v[j]) ++j;
    if (j < n) {
        int f = power(v[j], P - 2);
        for (int i = j; i < n; ++i) v[i] = mul(f, v[i]);
    }
    return j;
}

static void reduce(int *v, const int *u, int j, int n)
{
    int q = P - v[j];
    if (q != P)
        for (int i = j; i < n; ++i)
            v[i] = (int)(((int64_t)q * u[i] + v[i]) % P);
}

static int product5(int x, int z)
{
    int s = 0;
    while (x && z) {
        s += x % 5 * (z % 5);
        x /= 5;
        z /= 5;
    }
    return s % 5;
}

static int shift(int a, int x, int t)
{
    int y = 0, c = 1;
    while (a || x) {
        y += c * mod5(a % 5 + t * (x % 5));
        c *= 5;
        a /= 5;
        x /= 5;
    }
    return y;
}

static int cubic(int x)
{
    int s = 0;
    for (; x; x /= 5) {
        int a = x % 5;
        s += a * a * a;
    }
    return s % 5;
}

static int first_one(int x)
{
    if (!x) return 0;
    while (x % 5 == 0) x /= 5;
    return x % 5 == 1;
}

/* Project onto eigenvalue w^d of D(x,z) and read one affine section. */
static void make_cut(Work *w, Cut *c, int n, int x, int z, int d)
{
    int inc = 1, i = 0;
    require(x || z, "nonidentity");
    while ((x ? x : z) / inc % 5 == 0) inc *= 5;
    c->count = x ? 5 : 1;
    c->size = n / 5;
    for (int a = 0; a < n; ++a) {
        if (x ? a / inc % 5 != 0 : product5(z, a) != d) continue;
        require(i < c->size, "section length");
        for (int t = 0; t < c->count; ++t) {
            int k = t * (product5(z, a) - d) - 3 * t * t * product5(z, x);
            c->pos[i][t] = shift(a, x, -t);
            c->phase[i][t] = w->w[mod5(k)];
        }
        ++i;
    }
    require(i == c->size, "complete section");
}

static void apply(const Cut *c, const int *v, int *out)
{
    for (int a = 0; a < c->size; ++a) {
        int64_t s = 0;
        for (int j = 0; j < c->count; ++j)
            s += (int64_t)c->phase[a][j] * v[c->pos[a][j]];
        out[a] = (int)(s % P);
    }
}

static int dot5(const int *x, const int *y)
{
    int64_t s = 0;
    for (int i = 0; i < 5; ++i) s += (int64_t)x[i] * y[i];
    return (int)(s % P);
}

/* Two exact annihilating linear forms per triple. */
static void triple(Work *w, Triple *t, int a, int b, int c)
{
    int m[3][5], piv[3], free_col[2], row = 0;
    const int id[3] = {a, b, c};
    t->mask = BIT(a) | BIT(b) | BIT(c);
    for (int i = 0; i < 3; ++i) memmove(m[i], w->one[id[i]], sizeof m[i]);
    for (int j = 0; j < 5; ++j) {
        int k = row;
        while (k < 3 && !m[k][j]) ++k;
        if (k == 3) {
            require(j - row < 2, "independent triple");
            free_col[j - row] = j;
            continue;
        }
        for (int i = 0; i < 5; ++i) {
            int r = m[row][i];
            m[row][i] = m[k][i];
            m[k][i] = r;
        }
        require(normalize(m[row], 5) == j, "pivot");
        for (int i = 0; i < 3; ++i)
            if (i != row) reduce(m[i], m[row], j, 5);
        piv[row++] = j;
    }
    require(row == 3, "rank three");
    for (int i = 0; i < 2; ++i) {
        int *h = i ? t->b : t->a;
        int j = free_col[i];
        h[j] = 1;
        for (int r = 0; r < 3; ++r) h[piv[r]] = (P - m[r][j]) % P;
        for (int r = 0; r < 3; ++r)
            require(dot5(h, w->one[id[r]]) == 0, "annihilator");
    }
}

static void make_one(Work *w)
{
    int k = 0;
    for (int d = 2; d <= P / d; ++d) require(P % d != 0, "prime");
    w->w[0] = 1;
    w->w[1] = 77565402;
    require(w->w[1] != 1 && power(w->w[1], 5) == 1, "fifth root");
    for (int j = 2; j < 5; ++j) w->w[j] = mul(w->w[j - 1], w->w[1]);
    for (int i = 0; i < 5; ++i) w->one[i][i] = 1;
    for (int j = 0; j < 25; ++j)
        for (int i = 0; i < 5; ++i)
            w->one[5 + j][i] = w->w[(j / 5 * i * i + j % 5 * i) % 5];
    for (int a = 0; a < 30; ++a)
        for (int b = 0; b < a; ++b)
            for (int c = 0; c < b; ++c) {
                require(k < TRIPLES, "triple capacity");
                triple(w, &w->triples[k++], a, b, c);
            }
    require(k == TRIPLES, "triple coverage");
}

static uint32_t participation(const Work *w, const int *v)
{
    uint32_t m = 0;
    for (int j = 0; j < TRIPLES && m != ALL; ++j) {
        const Triple *t = &w->triples[j];
        if (!dot5(t->a, v) && !dot5(t->b, v)) m |= t->mask;
    }
    return m;
}

static int compare_column(const void *p, const void *q)
{
    const Column *a = p, *b = q;
    for (int i = 0; i < 25; ++i)
        if (a->a[i] != b->a[i]) return a->a[i] < b->a[i] ? -1 : 1;
    return 0;
}

static void make_two(Work *w)
{
    int k = 0;
    for (int i = 0; i < 25; ++i) w->states[k++].a[i] = 1;
    for (int u = 1; u < 25; ++u) if (first_one(u)) {
        for (int j = 0; j < 25; ++j) {
            if (u % 5 ? j % 5 != 0 : j / 5 != 0) continue;
            for (int a = 5; a < 30; ++a) {
                require(k < N, "line capacity");
                int *v = w->states[k++].a;
                for (int i = 0; i < 5; ++i) v[shift(j, u, i)] = w->one[a][i];
                normalize(v, 25);
            }
        }
    }
    require(k == 775, "points and lines");
    for (int q = 0; q < 3125; ++q) {
        int *v = w->states[k++].a;
        for (int i = 0; i < 25; ++i) {
            int a = i % 5, b = i / 5;
            int e = q % 5 * a * a + q / 5 % 5 * b * b + q / 25 % 5 * a * b
                    + q / 125 % 5 * a + q / 625 * b;
            v[i] = w->w[e % 5];
        }
    }
    require(k == N, "two-site count");
    qsort(w->states, N, sizeof(Column), compare_column);
    for (int i = 1; i < N; ++i)
        require(compare_column(&w->states[i - 1], &w->states[i]) < 0, "distinct rays");
}

static void image_table(Work *w)
{
    int j = 0;
    for (int x = 0; x < 25; ++x)
        for (int z = 0; z < 25; ++z) if (first_one(x + 25 * z)) {
            for (int d = 0; d < 5; ++d) {
                require(j < SHOTS, "cut capacity");
                make_cut(w, &w->cuts[j++], 25, x, z, d);
            }
        }
    require(j == SHOTS, "axis count");
    for (int i = 0; i < N; ++i) {
        Ray *r = &w->rays[i];
        int nc = 0;
        for (int k = 0; k < SHOTS; k += 5) {
            int active = 0, last = -1;
            for (int d = k; d < k + 5; ++d) {
                int v[5], id = 0;
                apply(&w->cuts[d], w->states[i].a, v);
                if (normalize(v, 5) == 5) {
                    r->image[d] = 31;
                    continue;
                }
                while (id < 30 && memcmp(w->one[id], v, sizeof v)) ++id;
                require(id < 30, "one-site image");
                r->image[d] = (unsigned char)id;
                ++active;
                last = d;
            }
            require(active == 1 || active == 5, "axis outcomes");
            if (active == 1) {
                require(nc < 6, "check capacity");
                r->check[nc++] = last;
            }
        }
        require(nc == 6, "check count");
    }
}

static int possible(const Work *w, int a)
{
    for (int k = 0; k < 6; ++k) {
        int c = w->rays[a].check[k], start = c - c % 5;
        for (int j = start; j < start + 5; ++j)
            if (j != c && !w->mask[j]) return 0;
    }
    return 1;
}

static int permits(const Work *w, int a, int b)
{
    for (int k = 0; k < 6; ++k) {
        int c = w->rays[a].check[k], start = c - c % 5;
        for (int j = start; j < start + 5; ++j)
            if (j != c && w->mask[j] != ALL &&
                !(w->mask[j] & BIT(w->rays[b].image[j]))) return 0;
    }
    return 1;
}

static int graph(Work *w, const Column *v)
{
    int n = 0;
    memset(w->degree, 0, sizeof w->degree);
    for (int j = 0; j < SHOTS; ++j) {
        int q[5];
        apply(&w->cuts[j], v->a, q);
        w->mask[j] = participation(w, q);
    }
    for (int a = 0; a < N; ++a) if (possible(w, a)) {
        for (int l = 0; l < n; ++l) {
            int b = w->keep[l];
            int ok = permits(w, a, b) && permits(w, b, a);
            w->edge[a][b] = (unsigned char)ok;
            w->degree[a] += ok;
            w->degree[b] += ok;
        }
        w->keep[n++] = a;
    }
    int out = 0;
    for (int l = 0; l < n; ++l) {
        int a = w->keep[l];
        if (w->degree[a] >= 3) w->keep[out++] = a;
    }
    return out;
}

static int insert(Column *span, int *piv, int n, Column v)
{
    for (int i = 0; i < n; ++i) reduce(v.a, span[i].a, piv[i], 25);
    int j = normalize(v.a, 25);
    if (j == 25) return 0;
    span[n] = v;
    piv[n] = j;
    return 1;
}


/* After both filters only small pools remain. Test each clique directly.
 * A full rank of five proves independence of the target as well. */
static void reject(Work *w, const Column *v, const int *id)
{
    Column span[5];
    int piv[5];
    ++w->checked;
    for (int i = 0; i < 4; ++i)
        if (!insert(span, piv, i, w->states[id[i]])) return;
    require(insert(span, piv, 4, *v), "four-ray cover");
}

static void cliques(Work *w, const Column *v, int *id, int depth, int bound)
{
    if (depth == 4) {
        reject(w, v, id);
        return;
    }
    for (int i = 3 - depth; i < bound; ++i) {
        int a = w->keep[i], j = 0;
        while (j < depth && w->edge[id[j]][a]) ++j;
        if (j != depth) continue;
        id[depth] = a;
        cliques(w, v, id, depth + 1, i);
    }
}
static int ordered(int x, int z)
{
    int last = 0;
    for (int i = 0; i < 4; ++i) {
        int a = x % 5, b = z % 5;
        int code = a ? a : b ? b + 5 : 10;
        if ((a && b) || code < last) return 0;
        last = code;
        x /= 5;
        z /= 5;
    }
    return 1;
}



/* A second postselection is free once three original columns vanish. */
static void verify_outcome(Work *w, const int *t, int x, int z, int d)
{
    int y[125], id[4];
    Cut c;
    Column v;
    make_cut(w, &c, 625, x, z, d);
    apply(&c, t, y);
    if (!x && z == 106) make_cut(w, &c, 125, 0, 1, 1);
    else make_cut(w, &c, 125, 86, 58, 0);
    apply(&c, y, v.a);
    int n = graph(w, &v);
    if (n > w->max_pool) w->max_pool = n;
    require(n <= 104, "degree filter");
    cliques(w, &v, id, 0, n);
    ++w->jobs;
}

static void sectors(Work *w)
{
    int t[625];
    for (int i = 0; i < 625; ++i) t[i] = w->w[cubic(i)];
    for (int x = 0; x < 625; ++x) for (int z = 0; z < 625; ++z) {
        if (!first_one(x + 625 * z) || !ordered(x, z)) continue;
        ++w->families;
        if (z) verify_outcome(w, t, x, z, 0);
        else {
            verify_outcome(w, t, x, z, 1);
            verify_outcome(w, t, x, z, 2);
        }
    }
    printf("Weyl families %d, sectors %d, largest pool %d, cliques %d\n",
           w->families, w->jobs, w->max_pool, w->checked);
    require(w->families == 200 && w->jobs == 235, "sector coverage");
    require(w->max_pool == 104 && w->checked == 210, "clique coverage");
}

/* Check a genuine four-term span inside the same dictionary and
 * the same graph test. The target is the sum of four point rays. */
static void control(Work *w)
{
    Column v = {{0}}, span[4];
    int id[4], piv[4], idx = 0;
    for (int a = 0; a < N && idx < 4; ++a) {
        int size = 0;
        for (int j = 0; j < 25; ++j) size += w->states[a].a[j] != 0;
        if (size != 1) continue;
        require(insert(span, piv, idx, w->states[a]), "control rank");
        id[idx++] = a;
        for (int j = 0; j < 25; ++j) v.a[j] += w->states[a].a[j];
    }
    require(idx == 4, "control size");
    for (int j = 0; j < SHOTS; ++j) {
        int q[5];
        apply(&w->cuts[j], v.a, q);
        w->mask[j] = participation(w, q);
    }
    for (int i = 0; i < 4; ++i) {
        require(possible(w, id[i]), "control vertex");
        for (int j = 0; j < 4; ++j) if (j != i)
            require(permits(w, id[i], id[j]), "control pair");
        reduce(v.a, span[i].a, piv[i], 25);
    }
    require(normalize(v.a, 25) == 25, "control span");
}

static int cube(int v) { return v * v * v; }

static int pow5(int n)
{
    int v = 1;
    for (int i = 0; i < n; ++i) v *= 5;
    return v;
}

/* Translations add a quadratic with coefficients
 * e_k^2 + u_k (u.x)^2 up to the invertible factor 3. */
static int pivots(int a, int b, int c, int *pos)
{
    int u[3] = {a, b, c}, v[3][6], rank = 0;
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j)
            v[k][j] = ((j == k) + u[j] * u[j] * u[k]) % 5;
        v[k][3] = 2 * a * b * u[k] % 5;
        v[k][4] = 2 * a * c * u[k] % 5;
        v[k][5] = 2 * b * c * u[k] % 5;
        for (int j = 0; j < 6; ++j) if (v[k][j]) {
            if (pos[j]) {
                int f = 5 - v[k][j];
                for (int h = 0; h < 6; ++h)
                    v[k][h] = (v[k][h] + f * v[pos[j] - 1][h]) % 5;
            } else {
                int f = cube(v[k][j]) % 5;
                for (int h = 0; h < 6; ++h) v[k][h] = v[k][h] * f % 5;
                pos[j] = k + 1;
                ++rank;
                break;
            }
        }
    }
    require(rank >= 2, "translation rank");
    return rank;
}

static int numerator(int *hist, int n)
{
    int sum = 0;
    for (int j = 0; j < 5; ++j) sum += hist[j] * hist[j];
    int top = 5 * sum - n * n;
    require(top >= 0 && top <= 100 * n, "mean square");
    return top;
}

static int plane(int a, int b, int c)
{
    int pos[6] = {0}, terms[125][7] = {{0}}, phase[125], best = 0;
    int count = pow5(9 - pivots(a, b, c, pos));
    for (int i = 0; i < 125; ++i) {
        int x = i % 5, y = i / 5 % 5, z = i / 25;
        int p[6] = {x*x, y*y, z*z, x*y, x*z, y*z};
        phase[i] = (cube(x) + cube(y) + cube(z) + cube(a*x + b*y + c*z)) % 5;
        terms[i][0] = x;
        terms[i][1] = y;
        terms[i][2] = z;
        int k = 3;
        for (int j = 0; j < 6; ++j) if (!pos[j]) terms[i][k++] = p[j];
    }
    for (int id = 0; id < count; ++id) {
        int q[7], h[5] = {0}, t = id;
        for (int j = 0; j < 7; ++j, t /= 5) q[j] = t % 5;
        for (int i = 0; i < 125; ++i) {
            int v = phase[i];
            for (int j = 0; j < 7; ++j) v += terms[i][j] * q[j];
            ++h[v % 5];
        }
        int score = numerator(h, 125);
        if (score > best) best = score;
    }
    return best;
}

static int full(void)
{
    int phase[625], terms[625][6], coord[625][4], best = 0;
    for (int i = 0; i < 625; ++i) {
        int k = 0;
        phase[i] = cubic(i);
        for (int j = 0; j < 4; ++j) {
            coord[i][j] = i / pow5(j) % 5;
            for (int h = 0; h < j; ++h) terms[i][k++] = coord[i][h] * coord[i][j];
        }
    }
    for (int l = 0; l < 625; ++l) {
        int *w = coord[l], offset[625];
        if (w[0] > w[1] || w[1] > w[2] || w[2] > w[3]) continue;
        for (int i = 0; i < 625; ++i) {
            offset[i] = phase[i];
            for (int j = 0; j < 4; ++j) offset[i] += coord[i][j] * w[j];
        }
        for (int id = 0; id < 15625; ++id) {
            int q[6], h[5] = {0}, t = id;
            for (int j = 0; j < 6; ++j, t /= 5) q[j] = t % 5;
            for (int i = 0; i < 625; ++i) {
                int v = offset[i];
                for (int j = 0; j < 6; ++j) v += terms[i][j] * q[j];
                ++h[v % 5];
            }
            int score = numerator(h, 625);
            if (score > best) best = score;
        }
    }
    return best;
}

static void fidelity(void)
{
    int best = 0;
    for (int a = 0; a < 5; ++a)
        for (int b = a; b < 5; ++b)
            for (int c = b; c < 5; ++c) {
                int s = plane(a, b, c);
                if (s > best) best = s;
            }
    int f = full();
    printf("Maximum numerators at sizes 125 and 625 are %d and %d\n", best, f);
    require(best == 8750 && f == 58750, "global bound");
}

int main(void)
{
    Work *w = calloc(1, sizeof *w);
    require(w != NULL, "allocation");
    make_one(w);
    make_two(w);
    image_table(w);
    control(w);
    sectors(w);
    fidelity();
    free(w);
    puts("Finite checks passed");
    return EXIT_SUCCESS;
}

/* SPDX-License-Identifier: MIT
 * Natsuki Yamaguchi (Copull) | https://copull.ai
 * https://github.com/copull-ai/proofs
 *
 * Exact finite checks for three cubic-phase ququints. See proof.md.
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
typedef struct { int count, size, pos[25][5], phase[25][5]; } Cut;
typedef struct { int check[6]; unsigned char image[SHOTS]; } Ray;
typedef struct { Column key; int id; } Record;
typedef struct {
    int w[5], one[30][5];
    Triple triples[TRIPLES];
    Cut cuts[SHOTS];
    Column states[N];
    Ray rays[N];
    unsigned char edge[N][N];
    int degree[N], keep[N];
    Record records[N];
    uint32_t mask[SHOTS];
    int jobs, families, special;
    long long triples_tested, collisions;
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

static void single_site(const Work *w)
{
    int f[5];
    for (int j = 0; j < 5; ++j) f[j] = w->w[cubic(j)];
    for (int a = 0; a < 30; ++a) for (int b = 0; b < a; ++b) {
        int u[5], v[5], t[5];
        memmove(u, w->one[a], sizeof u);
        memmove(v, w->one[b], sizeof v);
        memmove(t, f, sizeof t);
        int i = normalize(u, 5);
        require(i < 5, "nonzero ray");
        reduce(v, u, i, 5);
        reduce(t, u, i, 5);
        i = normalize(v, 5);
        require(i < 5, "independent pair");
        reduce(t, v, i, 5);
        require(normalize(t, 5) != 5, "single-site two-cover");
    }
    require(participation(w, f) != 0, "single-site triple control");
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

static int compare_record(const void *p, const void *q)
{
    const Record *a = p, *b = q;
    return compare_column(&a->key, &b->key);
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

static int independent(const Work *w, int a, int b, int c, int d)
{
    Column span[4];
    int piv[4], id[4] = {a, b, c, d};
    for (int i = 0; i < 4; ++i)
        if (!insert(span, piv, i, w->states[id[i]])) return 0;
    return 1;
}

/* Largest two indices first. For fixed a,b, the last two columns must
 * coincide projectively modulo span(a,b,target). Test full keys. */
static void exclude_four(Work *w, const Column *v, int n)
{
    for (int i = 3; i < n; ++i) {
        int a = w->keep[i];
        for (int j = 2; j < i; ++j) {
            int b = w->keep[j];
            if (!w->edge[a][b]) continue;
            Column span[4];
            int piv[4], size = 0;
            require(insert(span, piv, 0, w->states[a]) &&
                    insert(span, piv, 1, w->states[b]) &&
                    insert(span, piv, 2, *v), "early dependence");
            for (int k = 0; k < j; ++k) {
                int c = w->keep[k];
                if (!w->edge[a][c] || !w->edge[b][c]) continue;
                require(insert(span, piv, 3, w->states[c]), "zero residue");
                w->records[size].key = span[3];
                w->records[size++].id = c;
            }
            w->triples_tested += size;
            if (size < 2) continue;
            qsort(w->records, (size_t)size, sizeof(Record), compare_record);
            for (int k = 0; k < size; ++k)
                for (int h = k + 1; h < size; ++h) {
                    if (compare_record(&w->records[k], &w->records[h])) break;
                    int c = w->records[k].id, d = w->records[h].id;
                    if (!w->edge[c > d ? c : d][c < d ? c : d]) continue;
                    ++w->collisions;
                    require(!independent(w, a, b, c, d), "independent four-cover");
                }
        }
    }
}

/* The four surviving rays must be the four individual sum levels.
 * Check the true four-cover on all entries, including the missing line. */
static void unique_four(Work *w, const Column *v, int n, int lambda)
{
    int seen = 0;
    require(n == 4, "four-ray control count");
    for (int s = 0; s < 5; ++s) {
        Column line = {{0}};
        int factor = 0;
        for (int t = 0; t < 5; ++t)
            factor = (factor + w->w[mod5(-t*t*t + t*lambda*s)]) % P;
        require((factor != 0) == (s != 0), "bright Fourier entries");
        for (int j = 0; j < 25; ++j) if ((j % 5 + j / 5) % 5 == s) {
            line.a[j] = w->w[cubic(j)];
            require(v->a[j] == mul(factor, line.a[j]), "four-term identity");
        }
        if (!s) continue;
        normalize(line.a, 25);
        int i = 0;
        while (i < n && compare_column(&line, &w->states[w->keep[i]])) ++i;
        require(i < n, "line absent");
        seen |= 1 << i;
    }
    require(seen == 15, "all sum levels");
    ++w->special;
}

static int ordered(int x, int z)
{
    int last = 0;
    for (int i = 0; i < 3; ++i) {
        int a = x % 5, b = z % 5;
        int code = a ? a : b ? b + 5 : 10;
        if ((a && b) || code < last) return 0;
        last = code;
        x /= 5;
        z /= 5;
    }
    return 1;
}

static void sectors(Work *w)
{
    int t[125];
    for (int i = 0; i < 125; ++i) t[i] = w->w[cubic(i)];
    for (int x = 0; x < 125; ++x) for (int z = 0; z < 125; ++z) {
        if (!first_one(x + 125 * z) || !ordered(x, z)) continue;
        ++w->families;
        if (!x && z == 6) continue; /* Z on the first two sites */
        for (int d = z ? 0 : 1; d <= (z ? 0 : 2); ++d) {
            Cut c;
            Column v;
            make_cut(w, &c, 125, x, z, d);
            apply(&c, t, v.a);
            int n = graph(w, &v);
            if (x == 1 && z != 0 && z % 30 == 0) unique_four(w, &v, n, z / 30);
            else exclude_four(w, &v, n);
            ++w->jobs;
        }
    }
    printf("Weyl families %d, sectors %d, unique four-covers %d\n",
           w->families, w->jobs, w->special);
    printf("Quotient columns %lld, dependent collisions %lld\n",
           w->triples_tested, w->collisions);
    require(w->special == 4, "positive controls");
    require(w->families == 60 && w->jobs == 74, "sector coverage");
    require(w->triples_tested == 2107465 && w->collisions == 15375,
            "projective comparison count");
}

/* Score in units of 1/500. Affine offsets on planes add only
 * quadratic and lower terms. Translations absorb the squares in space. */
static int scores(int n, int u, int v, int r)
{
    int target[125], table[125][6], best = 0;
    int m = n == 125 ? 6 : n == 25 ? 5 : 2;
    int count = n == 125 ? 15625 : n == 25 ? 3125 : 25;
    for (int i = 0; i < n; ++i) {
        int a = i % 5, b = i / 5 % 5, c = i / 25;
        target[i] = cubic(shift(shift(shift(0, u, a), v, b), r, c));
        table[i][0] = a;
        table[i][1] = n == 125 ? c : a * a;
        table[i][2] = b;
        table[i][3] = n == 125 ? a * c : b * b;
        table[i][4] = a * b;
        table[i][5] = b * c;
    }
    for (int p = 0; p < count; ++p) {
        int hist[5] = {0}, coef[6], t = p, sum = 0;
        for (int j = 0; j < m; ++j) {
            coef[j] = t % 5;
            t /= 5;
        }
        for (int i = 0; i < n; ++i) {
            int k = target[i];
            for (int j = 0; j < m; ++j) k += table[i][j] * coef[j];
            ++hist[k % 5];
        }
        for (int j = 0; j < 5; ++j) sum += hist[j] * hist[j];
        int top = 5 * sum - n * n;
        require(top >= 0 && top % n == 0, "integral score");
        if (top / n > best) best = top / n;
    }
    return best;
}

static void fidelity(void)
{
    int best = 0, planes = 0;
    require(scores(5, 1, 0, 0) == 6, "single-site bound");
    for (int z = 1; z < 125; ++z) if (first_one(z)) {
        int q = 1, u = 0, v = 0;
        while (z / q % 5 == 0) q *= 5;
        for (int e = 1; e < 125; e *= 5) if (e != q) {
            int dir = shift(e, q, -product5(z, e));
            if (!u) u = dir;
            else v = dir;
        }
        require(u && v && !product5(z, u) && !product5(z, v), "plane basis");
        int score = scores(25, u, v, 0);
        if (score > best) best = score;
        ++planes;
    }
    require(planes == 31 && best == 30, "plane bound");
    require(scores(125, 1, 5, 25) == 36, "full-support bound");
    puts("Averaged fidelity maxima 6/20 on one site, 30/500 on planes, 36/500 on space");
}

int main(void)
{
    Work *w = calloc(1, sizeof *w);
    require(w != NULL, "allocation");
    make_one(w);
    single_site(w);
    make_two(w);
    image_table(w);
    puts("30 and 3900 distinct rays, 4060 triples, 780 two-site outcomes");
    fidelity();
    sectors(w);
    free(w);
    puts("Finite checks passed");
    return EXIT_SUCCESS;
}

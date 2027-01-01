/* SPDX-License-Identifier: MIT
 * Natsuki Yamaguchi (Copull) | https://copull.ai
 * https://github.com/copull-ai/proofs
 *
 * Two opposite outcomes for six square-root phases. See proof.md.
 * Four simultaneous columns represent the coefficients in Q(i).
 * A Pauli label on n qubits is x + 2^n z. A sign bit of one means -1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PRIME = 65521, RAYS = 36720, SLOTS = 131072, DIRECTIONS = 1024 };
typedef uint32_t Field;
typedef struct { Field v[4][64]; } Target;
typedef struct { Field v[5][16]; int pivot[5]; } Basis;
typedef struct { uint16_t digit[4]; } Code;
typedef struct { int k, mask, row[5], pivot[5], other[5]; } Space;
typedef struct {
    Field root[5], inverse[PRIME];
    Code code[RAYS + 1], sorted[RAYS];
    int count;
    uint64_t key[SLOTS];
    uint16_t head[SLOTS], link[RAYS + 1], size[SLOTS];
    int used[RAYS];
    Field table[4][625][3];
    uint32_t odd[32];
    int weight[64], allowed[DIRECTIONS];
    Target first;
    int groups, survivors, queries, relaxed;
} Work;

static void require(int ok, const char *why)
{
    if (!ok) {
        fprintf(stderr, "Check failed at %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static Field mul(Field x, Field y) { return x * y % PRIME; }

static void initialize(Work *w)
{
    for (int d = 2; d <= PRIME / d; ++d) require(PRIME % d != 0, "prime");
    w->root[1] = 1;
    w->root[2] = 24297;
    w->root[3] = PRIME - 1;
    w->root[4] = PRIME - w->root[2];
    require(mul(w->root[2], w->root[2]) == PRIME - 1, "imaginary unit");
    w->inverse[1] = 1;
    for (Field i = 2; i < PRIME; ++i) {
        w->inverse[i] = PRIME - mul(PRIME / i, w->inverse[PRIME % i]);
        require(mul(i, w->inverse[i]) == 1, "field inverse");
    }
    for (int t = 1; t < 64; ++t) w->weight[t] = w->weight[t >> 1] + t % 2;
    for (int t = 0; t < 32; ++t)
        for (int s = 0; s < 32; ++s) if (w->weight[t & s] & 1)
            w->odd[t] |= UINT32_C(1) << s;
}

/* Insert a row and keep reduced pivots. A product plus one residue
 * is at most 65521 * 65520, strictly below 2^32. */
static void clear_entry(Field *v, const Field *u, int j)
{
    Field c = PRIME - v[j];
    if (c == PRIME) return;
    for (int i = 0; i < 16; ++i) v[i] = (v[i] + c * u[i]) % PRIME;
}

static int insert(const Work *w, Basis *b, int n, Field *v)
{
    for (int i = 0; i < n; ++i) clear_entry(v, b->v[i], b->pivot[i]);
    int j = 0;
    while (j < 16 && !v[j]) ++j;
    if (j == 16) return 0;
    Field inv = w->inverse[v[j]];
    for (int i = 0; i < 16; ++i) v[i] = mul(v[i], inv);
    for (int i = 0; i < n; ++i) clear_entry(b->v[i], v, j);
    memmove(b->v[n], v, 16 * sizeof(Field));
    b->pivot[n] = j;
    return 1;
}

static void target(const Work *w, Target *t, int n)
{
    memset(t, 0, sizeof *t);
    for (int a = 0; a < (1 << n); ++a) {
        int k = w->weight[a];
        t->v[k % 4][a] = w->root[1 + k / 4];
    }
}

/* Read one point of each translation orbit, or solve the parity
 * equation at the first active digit. Ignore common nonzero factors. */
static void project(const Work *w, Target *out, const Target *in, int n, int q, int sign)
{
    int x = q & ((1 << n) - 1), z = q >> n, j = 0;
    int t = x ? x : z, bit = 1;
    require(t && z < (1 << n), "nonidentity label");
    while (!(t & bit)) bit *= 2;
    for (int a = 0; a < (1 << n); ++a) {
        if (x ? (a & bit) : ((w->weight[a & z] & 1) != sign)) continue;
        int b = a ^ x;
        int e = (w->weight[x & z] + 2 * (w->weight[z & b] + sign)) % 4;
        for (int i = 0; i < 4; ++i) {
            Field extra = x ? mul(w->root[1 + e], in->v[i][b]) : 0;
            out->v[i][j] = (in->v[i][a] + extra) % PRIME;
        }
        ++j;
    }
    require(j == 1 << (n - 1), "complete section");
}

/* Amplitude code 0 is absent. Codes 1 through 4 are powers of i.
 * Each base-five digit block packs four consecutive amplitudes. */
static void dictionary(Work *w, const Space *s)
{
    int k = s->k, parameters = 2 * k + k * (k - 1) / 2;
    for (int h = 0; h < 16; ++h) if (!(h & s->mask)) {
        for (int a = 0; a < (1 << parameters); ++a) {
            int v[16] = {0};
            for (int t = 0; t < (1 << k); ++t) {
                int u = h, e = 0, b = 2 * k;
                for (int i = 0; i < k; ++i) {
                    if (t >> i & 1) {
                        u ^= s->row[i];
                        e += (a >> (2 * i)) & 3;
                    }
                    for (int j = 0; j < i; ++j, ++b)
                        if ((t >> i) & (t >> j) & (a >> b) & 1) e += 2;
                }
                v[u] = 1 + e % 4;
            }
            require(w->count < RAYS, "dictionary capacity");
            Code *row = &w->code[++w->count];
            for (int j = 0; j < 4; ++j) {
                int *c = &v[4*j];
                row->digit[j] = (uint16_t)(c[0] + 5*c[1] + 25*c[2] + 125*c[3]);
            }
        }
    }
}

static int compare_code(const void *p, const void *q)
{
    const Code *a = p, *b = q;
    for (int i = 0; i < 4; ++i)
        if (a->digit[i] != b->digit[i]) return a->digit[i] < b->digit[i] ? -1 : 1;
    return 0;
}

static void distinct(Work *w)
{
    require(w->count == RAYS, "dictionary count");
    memmove(w->sorted, w->code + 1, sizeof w->sorted);
    qsort(w->sorted, RAYS, sizeof(Code), compare_code);
    for (int j = 1; j < RAYS; ++j)
        require(compare_code(&w->sorted[j - 1], &w->sorted[j]) < 0, "distinct rays");
}

/* Three linear forms on the quotient. A lost distinction can only
 * admit an extra case. Check annihilation before using the tables. */
static void annihilators(Work *w, const Basis *b)
{
    for (int k = 0; k < 3; ++k) {
        Field a[16], seed = (Field)(17 + 50 * k);
        a[0] = 1;
        for (int j = 1; j < 16; ++j) a[j] = mul(seed, a[j - 1]);
        for (int i = 0; i < 4; ++i) a[b->pivot[i]] = 0;
        for (int i = 0; i < 4; ++i) {
            Field v = 0;
            for (int j = 0; j < 16; ++j) v += mul(a[j], b->v[i][j]);
            a[b->pivot[i]] = (PRIME - v % PRIME) % PRIME;
        }
        for (int i = 0; i < 4; ++i) {
            Field v = 0;
            for (int j = 0; j < 16; ++j) v += mul(a[j], b->v[i][j]);
            require(v % PRIME == 0, "annihilation");
        }
        for (int j = 0; j < 4; ++j) for (int t = 0; t < 625; ++t) {
            Field sum = 0;
            int d = t;
            for (int m = 0; m < 4; ++m, d /= 5)
                sum += mul(a[4*j + m], w->root[d % 5]);
            w->table[j][t][k] = sum % PRIME;
        }
    }
}

static int rank_five(const Work *w, int zero, int head)
{
    Basis basis;
    int n = 0;
    for (int h = 0; h < 2; ++h) {
        for (int i = h ? head : zero; i; i = w->link[i]) {
            Field row[16];
            for (int j = 0; j < 4; ++j) {
                int v = w->code[i].digit[j];
                for (int m = 0; m < 4; ++m, v /= 5) row[4*j + m] = w->root[v % 5];
            }
            n += insert(w, &basis, n, row);
            if (n == 5) return 1;
        }
    }
    return 0;
}

static uint64_t projective_key(const Work *w, int i)
{
    const uint16_t *d = w->code[i].digit;
    Field f[3];
    for (int j = 0; j < 3; ++j)
        f[j] = (w->table[0][d[0]][j] + w->table[1][d[1]][j] +
                w->table[2][d[2]][j] + w->table[3][d[3]][j]) % PRIME;
    if (f[0]) {
        Field x = w->inverse[f[0]];
        return (uint64_t)PRIME * mul(x, f[1]) + mul(x, f[2]);
    }
    if (f[1]) return (uint64_t)PRIME * PRIME + mul(w->inverse[f[1]], f[2]);
    if (f[2]) return (uint64_t)PRIME * PRIME + PRIME;
    return UINT64_MAX;
}

static int possible(Work *w, Target *t)
{
    Basis b;
    ++w->queries;
    for (int j = 0; j < 4; ++j) if (!insert(w, &b, j, t->v[j])) {
        ++w->relaxed;
        return 1;
    }
    annihilators(w, &b);
    memset(w->head, 0, sizeof w->head);
    int zero = 0, nz = 0, n = 0;
    for (int i = 1; i <= RAYS; ++i) {
        uint64_t key = projective_key(w, i);
        if (key == UINT64_MAX) {
            w->link[i] = (uint16_t)zero;
            zero = i;
            ++nz;
            continue;
        }
        uint32_t h = (uint32_t)((key * UINT64_C(11400714819323198485)) >> 47);
        while (w->head[h] && w->key[h] != key) h = (h + 1) & (SLOTS - 1);
        if (!w->head[h]) {
            w->used[n++] = (int)h;
            w->key[h] = key;
            w->size[h] = 0;
        }
        w->link[i] = w->head[h];
        w->head[h] = (uint16_t)i;
        ++w->size[h];
    }
    for (int j = 0; j < n; ++j) {
        int r = w->used[j];
        if (nz + w->size[r] >= 5 && rank_five(w, zero, w->head[r])) return 1;
    }
    return nz >= 5 && rank_five(w, zero, 0);
}

/* Two bits, one for each possible signed check of a column. */
static int allowed(Work *w, int q)
{
    if (w->allowed[q]) return w->allowed[q] - 1;
    int mask = 0;
    for (int d = 0; d < 2; ++d) {
        Target v;
        project(w, &v, &w->first, 5, q, d);
        if (possible(w, &v)) mask |= 1 << (1 - d);
    }
    w->allowed[q] = mask + 1;
    return mask;
}

/* Given two commuting labels, exponent of the sign in their
 * Hermitian Pauli product. Here z is in the high five bits. */
static int product(const Work *w, int a, int b)
{
    int c = a ^ b;
    int e = w->weight[a & (a >> 5)] + w->weight[b & (b >> 5)]
          + 2 * w->weight[(a >> 5) & b] + 8 - w->weight[c & (c >> 5)];
    require(e % 2 == 0, "commuting labels");
    return e % 4 / 2;
}

static void signs(Work *w, int *label)
{
    int phase[32] = {0};
    uint32_t ok = UINT32_MAX;
    ++w->groups;
    for (int i = 4; i >= 0; --i) if (!allowed(w, label[1 << i])) return;
    for (int t = 1; t < 32; ++t) {
        int u = 1;
        while (!(t & u)) u *= 2;
        int v = t ^ u;
        if (v) {
            label[t] = label[u] ^ label[v];
            phase[t] = phase[v] ^ product(w, label[u], label[v]);
        }
        int y = allowed(w, label[t]);
        if (!y) return;
        if (y != 3) ok &= ((y - 1) ^ phase[t]) ? w->odd[t] : ~w->odd[t];
        if (!ok) return;
    }
    for (; ok; ok &= ok - 1) ++w->survivors;
}

/* X projection in reduced row form, diagonal checks in its orthogonal
 * complement. On pivot digits the translation lifts form a symmetric matrix. */
static void groups(Work *w, const Space *s)
{
    int k = s->k;
    for (int id = 0; id < (1 << (k * (k + 1) / 2)); ++id) {
        int label[32] = {0}, r = 0;
        for (int i = 0; i < k; ++i) {
            label[1 << i] = s->row[i];
            for (int j = 0; j < i; ++j, ++r) if (id >> r & 1) {
                label[1 << i] |= 1 << (s->pivot[j] + 5);
                label[1 << j] |= 1 << (s->pivot[i] + 5);
            }
            if (id >> r & 1) label[1 << i] |= 1 << (s->pivot[i] + 5);
            ++r;
        }
        for (int i = k; i < 5; ++i) {
            int h = s->other[i-k], z = 1 << h;
            for (int j = 0; j < k; ++j)
                z |= ((s->row[j] >> h) & 1) << s->pivot[j];
            label[1 << i] = z << 5;
        }
        signs(w, label);
    }
}

static void spaces(Work *w, int n)
{
    for (int mask = 0; mask < (1 << n); ++mask) {
        Space s = {.mask = mask};
        int m = 0, grid[6][2], h = 0;
        for (int i = 0; i < n; ++i) {
            if (mask >> i & 1) s.pivot[s.k++] = i;
            else s.other[h++] = i;
        }
        for (int i = 0; i < s.k; ++i)
            for (int j = 0; j < h; ++j) if (s.pivot[i] < s.other[j]) {
                require(m < 6, "row-form capacity");
                grid[m][0] = i;
                grid[m++][1] = s.other[j];
            }
        for (int b = 0; b < (1 << m); ++b) {
            for (int i = 0; i < s.k; ++i) s.row[i] = 1 << s.pivot[i];
            for (int i = 0; i < m; ++i) if (b >> i & 1)
                s.row[grid[i][0]] |= 1 << grid[i][1];
            if (n == 4) dictionary(w, &s);
            else groups(w, &s);
        }
    }
}

static int survivors(Work *w, const Target *t, int x, int z, int e)
{
    w->groups = w->survivors = 0;
    memset(w->allowed, 0, sizeof w->allowed);
    project(w, &w->first, t, 6, x + 64*z, e);
    spaces(w, 5);
    require(w->groups == 75735, "five-qubit label count");
    return w->survivors;
}

static void control(Work *w, const Target *t)
{
    Target four;
    target(w, &four, 4);
    require(possible(w, &four), "four-qubit positive control");
    require(survivors(w, t, 0, 1, 0) >= 6, "five-qubit positive control");
    /* The six products of one-qubit stabilizers span the symmetric
     * space on five qubits. Check every signed label for these rays. */
    for (int h = 1; h <= 3; ++h)
        for (int d = 0; d < 2; ++d)
            for (int u = 1; u < 32; ++u) {
                int q = (h & 1 ? u : 0) + (h & 2 ? 32*u : 0);
                int sign = d * (w->weight[u] % 2);
                require(allowed(w, q) & (1 << sign), "product check");
            }
    printf("Product controls passed with %d surviving five-qubit rays\n", w->survivors);
}

static void screen(Work *w, const Target *t)
{
    int jobs = 0, peak = 0;
    w->queries = w->relaxed = 0;
    for (int m = 3; m <= 4; ++m)
        for (int a = 0; a <= m; ++a)
            for (int b = 0; b <= a && a+b <= m; ++b) {
                int c = m-a-b;
                int x = (1 << (a+b)) - 1, z = ((1 << (b+c)) - 1) << a;
                for (int e = 0; e < 2; ++e) {
                    if (e && ((a+b)%2 || c%2 || (a == b && a%2))) continue;
                    if (e && (a == 4 || c == 4)) continue;
                    int count = survivors(w, t, x, z, e);
                    printf("X%d Y%d Z%d outcome bit %d survivors %d\n", a,b,c,e,count);
                    require(count < 6, "six columns still possible");
                    if (count > peak) peak = count;
                    ++jobs;
                }
            }
    require(jobs == 18 && peak == 2, "representative coverage");
    printf("%d sectors, %d second outcomes including %d rank drops\n",
           jobs, w->queries, w->relaxed);
}

int main(void)
{
    Work *w = calloc(1, sizeof *w);
    Target t;
    require(w != NULL, "allocation");
    initialize(w);
    spaces(w, 4);
    distinct(w);
    target(w, &t, 6);
    control(w, &t);
    screen(w, &t);
    free(w);
    puts("All sector checks passed");
    return EXIT_SUCCESS;
}

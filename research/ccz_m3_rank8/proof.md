# Exact lower bound $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$

This document is a self-contained mathematical proof and verification map for
`bounds/CCZ-m3-lower-8.json`, establishing that the exact complex stabilizer
rank of three copies of the three-qubit controlled-$Z$ magic state
$|\mathrm{CCZ}\rangle = 8^{-1/2}\sum_{a,b,c \in \mathbb{F}_2}(-1)^{abc}|abc\rangle$
satisfies $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$. Together with the
explicit eight-term product witness in `bounds/CCZ-m3-upper-8.json`, this
settles $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) = 8$.

The proof uses $\chi(|\mathrm{CCZ}\rangle) \ge 2$ (`bounds/CCZ-m1-lower-2.json`)
and $\chi(|\mathrm{CCZ}\rangle^{\otimes 2}) = 4$ (`bounds/CCZ-m2-lower-4.json`
and `bounds/CCZ-m2-upper-4.json`) as cited prerequisites. Every remaining
finite classification and exclusion is rebuilt and asserted from scratch by
`verify_challenge/cert_ccz_m3_rank8.py` in exact integer, Gaussian-integer
($\mathbb{Z}[i]$), and prime-field arithmetic, with zero floating-point margins
and zero stored search outputs.

---

## 1. Conventions, symmetries, and the measurement rule

Flip all three bits of each $|\mathrm{CCZ}\rangle$ block by the local Clifford
$X^{\otimes 3}$. This moves the unique minus sign from $|111\rangle$ to
$|000\rangle$:
$$
f(x) = 1 - 2[x = 0] \quad (x \in \mathbb{F}_2^3), \qquad
F_2 = f \otimes f, \qquad
F = f^{\otimes 3}.
$$
Label the three three-qubit blocks $A, B, C$. Stage 0 of
`verify_challenge/cert_ccz_m3_rank8.py` compares the C++ target vector `cube()`
(`stage_joint dump_cube`) and Python `f_cube()` directly against
$16\sqrt{2}\,(X^{\otimes 9}|\mathrm{CCZ}\rangle^{\otimes 3})$ from
`stabrank_verify.target_vector("CCZ", 3)` at all $512$ basis entries.

Suppose for contradiction that seven nonzero complex stabilizer terms sum to
$F$:
$$
F = \sum_{j=1}^7 c_j |\phi_j\rangle.
$$
This includes every shorter expansion (a term may be split into proportional
nonzero terms; repeated rays are allowed). Every stabilizer state $|\phi\rangle$
on $n$ qubits has amplitudes supported on an affine subspace $t_0 + W \subseteq \mathbb{F}_2^n$
of the form
$$
\phi(t_0 + w) = \alpha\, i^{\ell(w)} (-1)^{q(w)} \qquad (w \in W),
\tag{1}
$$
where $\ell : W \to \mathbb{F}_2$ is linear and $q : W \to \mathbb{F}_2$ has
degree at most $2$. Equivalently, $|\phi\rangle$ is the unique ray fixed by a
maximal commuting subgroup $S$ of $2^n$ Hermitian signed Paulis.

We use the Hermitian Pauli convention
$$
R(x, z, s)|j\rangle = (-1)^{s + z \cdot j}\, i^{x \cdot z}\, |j \oplus x\rangle,
\qquad x \cdot z \in \{0, 1\}.
\tag{2}
$$
A flip $x \ne 0$ is called *even* or *odd* according to $x \cdot z \bmod 2$. On
one three-qubit block, $\mathrm{X}$ and $\mathrm{Y}$ denote nonzero even and
odd flips respectively, and $\mathrm{Z}$ denotes a non-identity diagonal label.
A *full flip* is nonzero on all three blocks.

**Symmetry group fixing $F$.** For any affine bijection $g \in \mathrm{AGL}(3,2)$
(order $1344$), the map $|x\rangle \mapsto f(x) f(gx) |gx\rangle$ fixes $f$.
Its sign exponent $[x=0] \oplus [gx=0]$ has degree at most $2$ on $\mathbb{F}_2^3$
because the two cubic terms $x_1 x_2 x_3$ cancel; hence the correction after
the affine permutation $g$ is a **diagonal Clifford** operator, making the
combined map a real Clifford symmetry of $f$. Independent local actions on
$A, B, C$ together with block permutations ($S_3$) give a Clifford symmetry
group of order $6 \cdot 1344^3$ preserving $F$.

**Measurement reduction.** If a non-identity signed Pauli $P$ fixes $|\phi_1\rangle$
($P|\phi_1\rangle = +|\phi_1\rangle$), then the orthogonal projector
$\frac{1}{2}(I - P)$ annihilates $|\phi_1\rangle$ and maps every other
stabilizer term to a stabilizer term (or zero); decoding $P$ onto a pivot qubit
and discarding it reduces $\chi(F_{-P}) \le 6$. If two commuting checks
$P \in S_1$ and $Q \in S_2$ fix two distinct terms ($Q \notin \{\pm I, \pm P\}$),
then setting $G = -P$ and $H = -Q$ gives $T = (I + G)(I + H)F$ with $\chi(T) \le 5$
(and $\chi(T) \le 4$ if $-P$, $-Q$, or $-PQ$ also fixes a third term).

**Lifting lemma.** Suppose $P$ is a non-identity Hermitian signed Pauli on $n$
qubits, decoded onto one qubit. If a stabilizer state $|\psi\rangle$ has
nonzero projection $|\psi_0\rangle$ on the $+1$ eigenspace of $P$:
1. Every $(n-1)$-qubit check $h$ of $|\psi_0\rangle$ lifts to a check
   $h_{\mathrm{lift}} \in \{\widetilde h, \widetilde h P\}$ of $|\psi\rangle$
   (and for a two-generator group $\langle G, H\rangle$, to one of the four
   coset elements $\widetilde h M_j$ with $M_j \in \{I, G, H, GH\}$).
2. The opposite-branch slice $|\psi_1\rangle$ on the $-1$ eigenspace of $P$ is
   either $0$ or a fourth-root multiple $i^k$ ($k \in \{0,1,2,3\}$) of a
   Pauli translate of $|\psi_0\rangle$ (produced by a joining generator of
   $|\psi\rangle$ that anticommutes with $P$). On $n-1$ qubits there are
   $2^{n-1}$ cosets modulo the unsigned stabilizer of $|\psi_0\rangle$, giving
   $1 + 2 \cdot 2^{n-1}$ real signed translates (including $0$).

---

## 2. Cut bound: at most four terms factor across a $(3, 6)$ cut

On two qubits define $\mathrm{CS}(t) = i^{[t=0]}$ and $\mathrm{O}(t) = 1 - [t=0]$.
An *allowed local measurement* on one three-qubit block selects either outcome
of a $\mathrm{Y}$ label, or the outcome of an $\mathrm{X}$ label with sign
$$
\epsilon(z) = \begin{cases} 1 & z = 0, \\ -1 & z \ne 0, \end{cases}
$$
matching the sign of $\langle f | R(x, z, 0) | f \rangle$. For an odd flip $x$,
choosing representatives with $z \cdot t = 0$ of the four cosets $\{t, t\oplus x\}$
gives decoded entries proportional to $f(t) - \sigma i f(t \oplus x)$: three
entries equal $1 - \sigma i$ and the entry at $0$ equals $-1 - \sigma i$ (ratio
$-\sigma i$), which is $\mathrm{CS}$ up to scale and a two-qubit Clifford
($56$ odd signed Paulis). For an even flip $x$, using a linear transversal
gives $f(t) + \epsilon(z)(-1)^{z \cdot t} f(t \oplus x)$: if $z = 0$ only the
zero pair cancels, while if $z \ne 0$ one nonzero pair in $\ker z$ cancels
and the remaining three entries have equal magnitude $\pm 2$, giving
$\mathrm{O}$ up to scale and a two-qubit Clifford ($28$ even signed Paulis).
These $56 + 28$ contractions are verified directly by
`ccz_cut.check_local_projections_and_aux`.

### Computation 1 (Local data and two-copy catalog)

1. **One-copy pairs (`ccz_cut.check_local_rays_and_spans`).** Of the $1080$
   three-qubit stabilizer rays, exactly $926$ overlap $f$. The $15$ two-term
   decompositions of $f$ are the $7$ partitions into complementary affine
   planes (support sizes $(4, 4)$) and the $8$ pairs $2f(t)\delta_t$,
   $f - 2f(t)\delta_t$ (support sizes $(1, 8)$). Every two-dimensional plane
   containing $f$ and spanned by two stabilizer rays contains no other
   stabilizer ray.
2. **Lower bounds on $F_2$, $\mathrm{CS}\,f$, $\mathrm{O}\,f$, and three
   measured blocks.**
   - $\chi(F_2) = 4$ (cited from `bounds/CCZ-m2-lower-4.json` and
     `bounds/CCZ-m2-upper-4.json`).
   - $\chi(\mathrm{CS}^3), \chi(\mathrm{CS}^2\mathrm{O}), \chi(\mathrm{CS}\,\mathrm{O}^2) \ge 6$
     (`stage_cut local_blocks`, `ccz_cut.check_local_projections_and_aux`).
     *Proof:* Suppose five terms suffice on one of these six-qubit states. A
     signed Pauli acting nontrivially on all three two-qubit blocks with at
     least one flip has $2(15^3 - 3^3) = 6696$ possibilities. Using the
     Clifford symmetries of $\mathrm{CS}$ (all $24$ affine permutations $\pi$
     of $\mathbb{F}_2^2$ with phase $i^{[\pi t=0]-[t=0]}$) and $\mathrm{O}$
     (all $6$ permutations fixing $0$ with optional sign $(-1)^{[t=0]}$),
     sorting equal blocks reduces the $6696$ operators to $6, 16, 22$ signed
     representatives ($44$ total). If any representative fixes one of five
     terms, its five-qubit opposite branch must have rank $\le 4$. Recursively
     requiring full groups down to exact two-qubit stabilizer checks and
     testing all four-column spans modulo $p = 1000033 > 4^4$ (`core.hpp:checkspan`)
     finds fewer than $5000$ five-qubit groups (max $176$) and **zero**
     four-column spans on all $44$ representatives. Thus no term check can act
     on all three blocks with a flip. Now in any six-qubit stabilizer group of
     order $64$, at most $16$ elements are trivial on a fixed two-qubit block
     (their restriction to the remaining four qubits is isotropic), so at least
     $$
     64 - (1 + 3 \cdot 15) = 18
     $$
     elements act nontrivially on all three blocks. All $\ge 18$ must therefore
     be diagonal, forcing the diagonal subgroup (whose order is a power of $2$)
     to have order $\ge 32$. Hence every term has support size at most $64/32 = 2$,
     so five terms cover at most $10$ computational basis states, contradicting
     the target support sizes $64, 48, 36$. Thus all three states have rank
     $\ge 6$.
3. **Two-copy projection bounds (`stage_cut pairs`, `ccz_cut.classify_four_term_lifts`).**
   Testing all nine representative five-qubit opposite branches of $F_2$ for
   three-term spans modulo $p = 1000033$ gives:
   - $\mathrm{Y}I, \mathrm{Y}\mathrm{X}, \mathrm{Y}\mathrm{Z}$ (both signs,
     $6$ jobs) and negative $\mathrm{X}I$ ($z = 0$, $1$ job): $32$ five-qubit
     rays and **`hit = 0`** spanning triples per job.
   - $\mathrm{Y}\mathrm{Y}$ (both signs, $2$ jobs): $128$ rays and **`hit = 16`**
     spanning triples per sign, each solved over $\mathbb{Z}$ with nonzero
     coefficients and support sizes $(1, 32, 32)$, lifting to $576$ six-qubit
     identities per sign ($1152$ total).
   In particular: $\mathrm{Y}I$ gives $\chi(\mathrm{CS}\,f) \ge 4$; negative
   $\mathrm{X}I$ gives $\chi(\mathrm{O}\,f) \ge 4$; $\mathrm{Y}\mathrm{X}$
   gives $\chi(\Pi_{\mathrm{Y}\mathrm{X}} F_2) \ge 4$; and every $\mathrm{Y}\mathrm{Y}$
   minimum triple has support sizes $(1, 32, 32)$.
4. **Complete four-term catalog of $F_2$ (`stage_cut cats`).**
   - *No odd checks / alignment:* By the zero-hit $\mathrm{Y}I, \mathrm{Y}\mathrm{X}, \mathrm{Y}\mathrm{Z}$
     tests and block symmetry, no check in any four-term expansion of $F_2$ has
     odd total parity; hence every term is real (and coefficients are real by
     linear independence, since $\chi(F_2) = 4$). The zero-hit negative
     $\mathrm{X}I$ test excludes any local even flip with the wrong sign
     relative to $\epsilon(z)$, so **every three-qubit factor of a product term
     is aligned**.
   - *Entangled terms:* Any entangled term in a four-term expansion of $F_2$
     must carry a $\mathrm{Y}\mathrm{Y}$ check (otherwise both local images are
     isotropic of dimension $\le 3$, forcing the six-dimensional group to split
     as their product). Moving that check to the $\mathrm{Y}\mathrm{Y}$
     representative and lifting all $16$ triples per sign over all $65^3$
     real translates yields $576 \times 2 = 1152$ lifts; closing under
     $\mathrm{AGL}(3,2)^2$ produces exactly $32928$ entangled four-term
     decompositions ($9408$ with one entangled term, $23520$ with two).
   - *Product expansions:* Writing $ff^T = AB^T$ with four columns each gives
     $1 \ge \mathrm{rank}(A) + \mathrm{rank}(B) - 4$ with both ranks $\ge 2$,
     so one side spans a two-dimensional plane containing $f$ (one of the $15$
     minimum pairs), and each of its two rays pairs with an independent minimum
     pair on the other side, giving $2 \cdot 15^3 - 15^2 = 6525$ product
     decompositions.
   - *Unique scaling and direct alignment check:* Across all
     $6525 + 32928 = 39453$ four-term identities, `stage_cut cats` verifies all
     $27556$ distinct rays appear with a unique real scaling and directly
     checks every factoring ray in the catalog to confirm **`misaligned = 0`**.

### Local spaces and alignment

The *local space* $S_A$ of a term on $A$ is its column space across the cut
$A \mid BC$; by partial trace of the group average it is a stabilizer code
projector whose dimension $d$ corresponds to $8/d$ signed checks supported on
$A$ (with $d = 1$ iff the term factors on $A \mid BC$). A local space is
*aligned* if no allowed local measurement annihilates it (equivalently, it has
no $\mathrm{Y}$ check and every $\mathrm{X}$ check has sign $\epsilon(z)$);
otherwise it is *misaligned*. Enumerating subgroups of allowed checks across
all $1080$ three-qubit stabilizer groups gives $169$ aligned spaces of
dimension $> 1$ ($1, 42, 126$ with $0, 1, 2$ independent checks) plus $30$
aligned rays (support sizes $1, 4, 8$ with counts $8, 14, 8$), for $199$
aligned spaces in total.

### Proposition 1 (Cut bound)

*On any $(3, 6)$ cut separating one block from the other two, at most four of
the seven terms factor.*

*Proof.* Without loss of generality consider $A \mid BC$ and suppose five
specified terms factor:
$$
f \otimes F_2 = \sum_{j=1}^5 a_j \otimes b_j + U + V,
\tag{3}
$$
with $a_j, b_j$ stabilizer vectors (scalars absorbed) and $U, V$ arbitrary
stabilizer terms with local spaces $U_A, V_A, U_B, V_B, U_C, V_C$.

#### Lemma 1 (`lem:line`: the two possible factors on $BC$)

*If a term in (3) is removed by an allowed measurement on $A$, then the $BC$
factor $b_j$ of any **different** specified term in (3) is either (a) a product
of two aligned rays, or (b) a ray supported on two two-point lines (one per
block) with entries proportional to $(1, ia, ib, ab)$ ($a, b \in \{\pm 1\}$) in
local order $00, 10, 01, 11$.*

*Proof.* Three allowed measurements (one per block, at least one odd) produce a
target $\mathrm{CS}^3, \mathrm{CS}^2\mathrm{O}$, or $\mathrm{CS}\,\mathrm{O}^2$
of rank $\ge 6$ by Computation 1(2), so they cannot remove two different terms.
In particular no allowed single-block measurement on $B$ or $C$ can remove
$a_j \otimes b_j$ (we could take an odd measurement on the third block).

If one block of $b_j$ is computationally fixed, $b_j$ factors across it; the
point factor has only diagonal checks (hence is aligned), and the other factor
is aligned because even leaving the fixed block unmeasured and projecting $f$
with an odd flip on the third block satisfies
$$
\chi(X \otimes X' \otimes f) \ge \chi(X \otimes X' \otimes \mathrm{CS}) \ge 6
\qquad (X, X' \in \{\mathrm{CS}, \mathrm{O}\}),
$$
so removing a second term would leave $\le 5$ terms for a rank-$\ge 6$ target.

Suppose both blocks of $b_j$ vary, with direction space $W \subseteq \mathbb{F}_2^6$.
No check of $b_j$ can flip both blocks with an odd local factor on either
block: otherwise choosing allowed local eigenvalues whose product rejects that
check (using the free sign of the odd factor) removes both terms. Hence every
lift of every simultaneous flip $(h, k) \in W$ ($h \ne 0, k \ne 0$) is locally
even on both blocks. Varying a lift's phase mask by any $(z, w) \in W^\perp$
forces $h \cdot z = k \cdot w = 0$, so $(h, 0), (0, k) \in W$. Since the two
projection kernels are proper and cannot cover $W$, every simultaneous flip
splits, whence $W = W_B \oplus W_C$. Writing the mixed quadratic sign in (1) as
$s^T M t$, local evenness of $(h, k)$ requires the linear functional
$k \mapsto h^T M k$ on $W_C \setminus \{0\}$ to be constant for every fixed
$h \ne 0$. If $\dim W_C \ge 2$, evaluating at independent $k_1, k_2, k_1 + k_2$
forces $h^T M = 0$; symmetrically if $\dim W_B \ge 2$. Thus $M = 0$ (aligned
product, case (a)) or $\dim W_B = \dim W_C = 1$ with $M = 1$, where local
evenness forces both linear exponents to be odd, giving case (b). $\square$

#### Lemma 2 (`lem:UV`: alignment of $U_A$ and $V_A$)

*Both $U_A$ and $V_A$ are aligned.*

*Proof.* If one of $U_A, V_A$ is misaligned, remove that term with an allowed
measurement on $A$. Lemma 1 applies to all five specified terms, so each of
their $B$ local spaces is one of $58$ types ($30$ aligned rays plus $28$
two-point lines). For each type, form its bitmask of killing bras among the
$926$ bras overlapping $f$ (for a line, bras vanishing at both points).
Enumerating nondecreasing $5$-element multisets of these $58$ types and pruning
prefixes whenever a bra kills three factors (`ccz_cut.check_local_rays_and_spans`,
`_search_cover(masks + lines, 5, 2)`) yields prefix counts
$$
1, \quad 58, \quad 1\,711, \quad 3\,992, \quad 2\,556, \quad 0
$$
for lengths $0$ through $5$. Hence some overlapping bra on $B$ kills three
specified terms, leaving at most three terms for $\mathrm{CS}\,f$ or
$\mathrm{O}\,f$, contradicting Computation 1(3). $\square$

#### Normalized contractions, ratio tests (i)–(iii), and `killtwo`

Contracting one block with any overlapping bra $\langle t|$ ($\langle t|f\rangle \ne 0$)
can kill at most three of the seven terms (since $\chi(F_2) = 4$,
`bounds/CCZ-m2-lower-4.json`). Whenever $\langle t|$ kills three specified
terms, dividing by $\langle t|f\rangle$ yields a four-term expansion of $F_2$
at unit scale, so by Computation 1(4):
- For every surviving specified factor $a$, the ratio
  $\langle t|a\rangle / \langle t|f\rangle$ is constant across all such bras
  (its partner $b$ is fixed and has a unique scaled contribution in the catalog).
- For each remaining term $U$ or $V$ with local space $S$ and orthogonal
  projector $P_S$, writing its Schmidt expansion $\lambda \sum_k e_k \otimes w_k$
  shows its normalized contraction is $\lambda \sum_k \overline{\langle e_k | v_t\rangle} w_k$
  where $v_t = P_S t / \langle f|t\rangle$ (a fixed antilinear isometry of $v_t$).
  Since both $U$ and $V$ must survive every bra killing three specified terms,
  their local spaces must satisfy:
  - **(i)** $v_t \ne 0$ for every such bra $t$;
  - **(ii)** proportional $v_t, v_{t'}$ are equal (same ray $\implies$ same unique scaled contribution);
  - **(iii)** every inner product $\langle v_t | v_{t'} \rangle$ is real (all catalog contributions are real, and the antilinear isometry conjugates inner products up to a positive factor).

Two linear-algebraic inclusions also hold:
- **Column-space invariance:** Solving (3) for $f$ or for any single term shows
  that the span of $f$ and all seven local spaces on a block does not shrink on
  deleting $f$ or any single term's local space.
- **`killtwo` inclusion:** On $A$, for every pair $1 \le i < j \le 5$,
  $$
  f \in U_A + V_A + \mathrm{span}(a_i, a_j).
  \tag{4}
  $$
  If (4) failed, a linear functional on $A$ vanishing on $U_A + V_A + \mathrm{span}(a_i, a_j)$
  with value $1$ on $f$ would leave at most three stabilizer terms ($b_k$ for
  $k \notin \{i, j\}$) summing to $F_2$, contradicting $\chi(F_2) = 4$
  (`bounds/CCZ-m2-lower-4.json`).

#### Aligned/misaligned split and exhaustive exclusion (`ccz_cut.run_cut_exclusions`)

- **Case A (at least four specified factors on $A$ are aligned):** Choose four
  aligned rays among the $30$ and one arbitrary ray among the $1080$, pruning
  prefixes where a bra kills four factors or violates ratio constancy. Modulo
  $\mathrm{AGL}(3,2)$ symmetries, exactly $424$ five-product orbits survive
  ($392$ with four aligned rays, $32$ with five; every orbit has a bra killing
  three). Filtering the $199$ aligned spaces for $U_A, V_A$ by tests (i)–(iii)
  leaves eligible spaces in $23$ four-aligned and $32$ five-aligned orbits;
  testing all unordered pairs $(U_A, V_A)$ against all $10$ `killtwo`
  inclusions (4) and column-space invariance (deleting $f$, $U_A$, or $V_A$)
  modulo $p = 998244353 > 8^8$ leaves **0** passing pairs. The same exclusion
  applies to any block with five factors of which at least four are aligned.

- **Case B (at least two specified factors on $A$ are misaligned):** For each
  $j \in \{1,\dots,5\}$ there is a *different* misaligned $a_k$, so Lemma 1
  applies to all five $b_j$. Neither $U$ nor $V$ can be misaligned on $B$ or
  $C$ (otherwise removing it there, removing a different term on $A$, and
  taking an odd measurement on the third block leaves $\le 5$ terms for a
  rank-$\ge 6$ target). On $B$, enumerate $5$-multisets of the $58$ local types
  (no bra kills four). At any bra killing three specified terms, every
  surviving specified factor yields a product term on $AC$ whose $A$-factor
  must be aligned (Computation 1(4)); hence the killed triple must contain
  every misaligned $A$-index, forcing at least two indices to be killed by
  *every* killing bra. Moreover, if a line $(1, ia, ib, ab)$ survived a bra
  with entries $r, s$ on its two points, its $C$-projection $(r + ias, ibr + abs)$
  would have to be an aligned ray (no aligned ray has support $2$), forcing
  $r, s \ne 0$ and $s/r = \pm i$. Exhausting all $5$-multisets under these bra
  tests verifies that every line is killed at every killing bra, yields
  $812, 3360, 2044$ multisets with $1, 2, 3$ lines (and $0$ with $4$ or $5$
  lines), and reduces modulo $\mathrm{AGL}(3,2)$ to $5, 12, 9$ orbits
  (zero-line lists are already ruled out by Case A on $B$).

  For each orbit, filter the $199$ aligned spaces for $U_B, V_B$ by (i)–(iii),
  discarding choices giving five single-ray factors on $B$ (ruled out by
  Case A). Every valid triple must also satisfy:
  1. *Eight-deletion column-space invariance:* forming the span of $f$ and all
     seven $B$-spaces (each line given by its two computational basis vectors),
     deleting $f$ or any one of the seven spaces preserves rank.
  2. *The $B$-analogue of `killtwo`:* for every pair of the five specified
     $B$-spaces $L_i, L_j$, $f \in U_B + V_B + L_i + L_j$. Indeed, if a linear
     functional on $B$ vanished on the right and took value $1$ on $f$, at most
     three specified terms would remain on $AC$, each line supported on at most
     two $C$-points with the same $A$-ray on both:
     - $0$ lines: $\le 3$ product terms for $F_2$, contradicting $\chi(F_2) = 4$;
     - $1$ line: splitting its $C$-vector into two points gives either $\le 3$
       products or a four-product expansion of $F_2$ containing two distinct
       $C$-points with the same $A$-ray, impossible because by Computation 1(4)
       either the first split is on $C$ (two points cannot span $f$) or on $A$
       (the two terms sharing an $A$-ray must form a minimum pair for $f$ on
       $C$, impossible for two points);
     - $2$ or $3$ lines: pick a $C$-input outside their union of $\le 6$
       points; at most one stabilizer on $A$ would remain to span $f$,
       contradicting $\chi(f) \ge 2$ (`bounds/CCZ-m1-lower-2.json`).
  Only $1, 5, 3$ single-side choices survive for $1, 2, 3$ lines ($9$ total), and
  every surviving $U_B, V_B$ has dimension $\le 2$.

  *Joint $64$-entry rank criterion (`ccz_cut.run_cut_exclusions`):* Match pairs
  of surviving choices on $B$ and $C$ with the same line count $l \in \{1,2,3\}$,
  trying both matchings of $U, V$, all permutations of the $5-l$ products and
  $l$ lines, and all $4^l$ sign choices $(a, b) \in \{\pm 1\}^2$ per line:
  $$
  \sum_{l=1}^3 \binom{n_l + 1}{2}\, 2(5-l)!\, l!\, 4^l
  = 192 + 5760 + 9216 = 15\,168
  $$
  labelled assignments. Form the matrix $E$ with columns $F_2, b_1,\dots,b_5$
  and tensor bases for $U_B \otimes U_C$ and $V_B \otimes V_C$ (at most $14$
  columns on $64$ rows). Quotienting (3) by all columns of $E$ except $F_2$
  and $b_j$ gives $f \otimes [F_2] = a_j \otimes [b_j]$; since $f$ and $a_j$
  are linearly independent ($\chi(f) \ge 2$), applying linear functionals on
  $A$ with values $(1, 0)$ and $(0, 1)$ on $(f, a_j)$ forces $[F_2] = [b_j] = 0$.
  Hence deleting both $F_2$ and $b_j$ from $E$ must preserve rank for every
  $j \in \{1,\dots,5\}$. Evaluated modulo the prime $P_{\mathrm{joint}} = 2^{64} - 2^{32} + 1 > 14^{14}$
  (primality certified deterministically by Lucas's test with primitive root $7$
  on $P_{\mathrm{joint}} - 1 = 2^{32}\cdot 3 \cdot 5 \cdot 17 \cdot 257 \cdot 65537$),
  **zero** of the $15168$ assignments pass. This proves Proposition 1. $\square$

---

## 3. Independent local flips: excluding all 30 classes

### Proposition 2 (Independent flips)

*In any seven-term decomposition of $F$, no two distinct terms admit commuting
checks $P \in S_1, Q \in S_2$ whose flips are linearly independent on all three
blocks $A, B, C$.*

### 3.1 Classification into 30 classes (`ccz_classes`, `stage_joint verify_sym`)

Under the $1344$ real Clifford symmetries on one block, the $64^2$ ordered
local label pairs fall into $31$ unsigned classes, of which $8$ have
independent flips ($336$ pairs each). Forming commuting triples across $A, B, C$
with all four signs and modding out by block permutations and the $6$ ordered
bases of $\langle P, Q \rangle$ yields **$877$** signed joint orbits covering
all $\frac{4}{6}(2^{18}-1)(2^{17}-2)$ signed joint eigenspaces. Exactly **30**
orbits have local flip dimensions $(2, 2, 2)$, covering all
$(7\cdot 6\cdot 8^2)^3 \cdot \frac{1}{2} \cdot \frac{4}{6} = 6{,}473{,}908{,}224$
independent-flip joint outcomes ($18$ odd classes carrying $3/4$ of the mass
and $12$ real classes carrying $1/4$).

Transforming every class to standard flip masks $73$ and $146$ (bits $0$ and $1$
of each block) and retaining the $128$ coordinates with the two lowest bits
zero parameterizes each class by subtracted operators $G = -R_{73}(u)$,
$H = -R_{146}(v)$. `stage_joint verify_sym` (and `core.hpp:makeorbits`)
verifies directly on all $6{,}384$ symmetry maps across all $30$ classes that
every map is a valid Clifford automorphism fixing the decoded seven-qubit
target $T = (I+G)(I+H)F$ and matching C++ `transform` on all $32{,}766$ signed
seven-qubit labels.

### 3.2 Five-term classification of all 30 projected targets (`stage_joint`, `stage_real`, `ccz_orbits`)

1. **Rank $\ge 5$ on seven key classes (`stage_joint lower`, `lower28`).**
   For classes $\{0, 1, 5, 6, 12, 20, 28\}$, every non-identity seven-qubit
   label is tested by `canbethree` for whether its six-qubit opposite branch
   can have rank $\le 3$. The surviving counts are $40, 116, 72, 274, 74, 92, 26$
   respectively; none contains a full seven-qubit stabilizer group (`groups = 0`),
   so all seven targets have rank $\ge 5$ and any five-term expansion is
   linearly independent. For classes $5$ and $28$, the surviving masks
   (`lower5.bits`, `lower28.bits`) prune shared-check pairs in the five-term
   span search (a check shared by two of five terms would leave rank $\le 3$).
2. **Initial 26 classes (`stage_joint proof_batch`).**
   Testing every orbit representative under `check6_profile` (Section 5.1)
   gives exact per-class results (asserted individually in
   `cert_ccz_m3_rank8.py`):
   - **19 classes** (`2, 3, 4, 7, 8, 9, 10, 13, 15, 16, 17, 18, 21, 22, 23, 25, 26, 27, 29`,
     including all $18$ odd classes) fail the support cover bound
     $5 \cdot \max_g |\mathrm{supp}(g)| < |\mathrm{supp}(T)|$.
   - **5 classes** (`0, 11, 14, 19, 24`) pass the cover bound but admit **0**
     five-term spans modulo $p = 65537$ (`Sparse span excluded.`).
   - **2 classes** (`5` and `28`) yield unique candidate orbits (`8` sums in
     $1$ orbit for class $5$; `2` sums in $1$ orbit for class $28$), verified
     over $\mathbb{Q}$ by `ccz_orbits.verify_class5_and_28_exact_spans`:
     coefficients $(-2,-2,-1,-1,-8)$ on supports $(32,32,128,128,1)$ for class $5$,
     and $(-1,-1,-1,-1,-8)$ on supports $(128,128,128,128,1)$ for class $28$.
3. **Remaining four real classes `{1, 6, 12, 20}` (`odd_batch`, `stage_batch`, `lifts`, `residual`, `reduce_orbits`).**
   - `odd_batch` excludes every odd seven-qubit check orbit under the complex
     rank-$\le 4$ test `check<6, 2>` ($136, 311, 402, 800$ representatives in
     classes $1, 6, 12, 20$; $1649$ total, `possible = 0`). Thus every term in
     a five-term expansion of $T$ is a real stabilizer ray with real
     coefficients (by independence).
   - `stage_batch` exhausts all $216 + 411 + 518 + 924 = 2069$ even six-qubit
     branch orbits using real five-qubit necessary tests (`real.hpp`),
     partitioning them into **$784$** complete empty lists (`69, 62, 237, 416`),
     **$776$** complete nonempty lists (`88, 162, 179, 347`; $13{,}917$ exact
     four-term frames), and **$509$** conservatively retained undecided orbits
     (`59, 187, 102, 161`).
   - `lifts` lifts all $776$ complete nonempty orbits over all $1 + 2\cdot 64 = 129$
     real translates (none hits the $10^6$ budget), emitting $28, 83, 0, 3$ raw
     expansions before symmetry closure, and retains all $509$ undecided orbits
     in `remaining{id}.txt`. `stage_joint residual` excludes the residual masks
     (`Sparse span excluded.` for classes $1, 6$; `cover excluded` for $12, 20$).
   - Closing the emitted solutions under verified target symmetries gives all
     five-term expansions of the five surviving classes:

| Class | Weighted expansions | Orbits |
|---|---:|---:|
| 1 | 307 | 24 |
| 5 | 8 | 1 |
| 6 | 1,456 | 63 |
| 20 | 20 | 3 |
| 28 | 2 | 1 |
| **Total** | **1,793** | **92** |

### 3.3 Non-circular phased extension proof (`ccz_final.run_extension_proof`)

We now prove that none of the $92$ real rank-five orbits lifts to a seven-term
**complex** expansion of $F$.

Write $M_a = G^{a_1} H^{a_2}$ for $a \in \mathbb{F}_2^2$, and define the four
real decoded slices
$$
D_b w(j) = \sum_{a \in \mathbb{F}_2^2} (-1)^{a \cdot b} (M_a w)(4j)
\qquad (0 \le j < 128, \; b \in \mathbb{F}_2^2).
$$
The selected slice is $D_0$. The two removed terms have checks $-M_a, -M_c$
for one of the $3$ unordered pairs of distinct nonzero $a, c \in \mathbb{F}_2^2$,
giving $3 \times 92 = 276$ generator choices across the $92$ orbits.

1. **Admissible lifts of checks.** For each weighted surviving real column $y$,
   compute all $128$ signed seven-qubit checks $h = R(x, z, s)$ directly and
   embed $h$ on nine qubits as $\widetilde h$ (flip $4x$, phase $4z$ off the
   pivots, pivot phase bits fixed by commutation with $G, H$). By the lifting
   lemma, the original nine-qubit term's check lifting $h$ is one of the four
   operators $K_j = \widetilde h M_j$ ($j \in \mathbb{F}_2^2$). Whenever $M_a$
   and $K_j$ have independent flips on every block, $(M_a, -K_j)$ is a valid
   independent-flip selected pair removing two distinct original terms, so its
   joint class must belong to the currently allowed subset of rank-five classes
   (and symmetrically for $M_c$). The $12$ real classes are uniquely
   distinguished by the invariant pair `(sorted non-identity expectations on F,
   sorted per-block odd counts)`:

   | Class | 1 | 5 | 6 | 20 | 28 |
   |---|---|---|---|---|---|
   | Expectations | $(-64,-64,64)$ | $(-64,0,64)$ | $(-64,-64,0)$ | $(-64,0,0)$ | $(0,0,0)$ |
   | Odd counts | $(0,0,0)$ | $(0,1,1)$ | $(0,1,1)$ | $(1,1,2)$ | $(2,2,2)$ |

   If any check $h$ of any column $y$ has zero admissible lifts $K_j$, the
   generator choice $(a, c)$ is immediately excluded (`No lift`).
2. **Phased real-part test on the two single-extra-term outcomes.** For either
   outcome $b \in \{1, 2, 3\}$ with $a \cdot b \ne c \cdot b$, at most one of
   the two removed terms contributes to $D_b F$. For each surviving term, if
   every admissible lift $K_j$ of a check $h$ agrees on the sign bit
   $j \cdot b$, then any nonzero slice of that term on $D_b$ must have
   eigenvalue $(-1)^{j \cdot b}$ under $h$. Even for a **complex** nine-qubit
   term, its $D_b$ slice is $0$ or $i^k$ times a Pauli translate of $y$, so its
   **real part** is $0$ (if killed or if $i^k = \pm i$) or $\pm$ a real Pauli
   translate of $y$ obeying every forced eigenvalue bit (tested across all
   $128$ translation cosets modulo the unsigned stabilizer).
3. **Residual test `possible(v)`.** Since $D_b F$ is real, subtracting the sum
   of the five real parts leaves $v = \operatorname{Re}(\alpha |\psi\rangle)$
   for at most one complex seven-qubit stabilizer ray $|\psi\rangle$ and scalar
   $\alpha \in \mathbb{C}$. By (1), the entries of $\alpha |\psi\rangle$ on its
   affine support $S$ are $\pm \alpha$ on one affine half-space ($\ell = 0$)
   and $\pm i\alpha$ on the complementary half-space ($\ell = 1$). Taking real
   parts gives entries $\pm \operatorname{Re}\alpha$ and $\mp \operatorname{Im}\alpha$:
   - if $v = 0$, accepted;
   - if one of $\operatorname{Re}\alpha, \operatorname{Im}\alpha$ vanishes or
     $|\operatorname{Re}\alpha| = |\operatorname{Im}\alpha|$, $v$ has a single
     nonzero magnitude on an affine support with a degree-$\le 2$ sign;
   - if $0 < |\operatorname{Re}\alpha| \ne |\operatorname{Im}\alpha|$, $v$
     has exactly two nonzero magnitudes on equal-sized complementary affine
     halves of an affine support $S$, and its sign on $S$ still has degree
     $\le 2$ (flipping between the two halves adds at most the linear bit $\ell$).
   `ccz_final.run_extension_proof` checks these exact affine-support and
   degree-$\le 2$ binary-elimination conditions with no work limit.
4. **Non-circular cascade.** Testing classes $5, 20, 28$ first with *all five*
   rank-five classes allowed eliminates all three; testing class $6$ next with
   only $\{1, 6\}$ allowed eliminates class $6$; testing class $1$ last with
   only $\{1\}$ allowed eliminates class $1$:

| Class | Allowed | Choices | No lift | First outcome | Second outcome | Sums tested |
|---|---|---:|---:|---:|---:|---:|
| 5 | All five | 3 | 0 | 3 | 0 | 1,485 |
| 20 | All five | 9 | 7 | 2 | 0 | 126 |
| 28 | All five | 3 | 3 | 0 | 0 | 0 |
| 6 | $\{1, 6\}$ | 189 | 74 | 113 | 2 | 78,775 |
| 1 | $\{1\}$ | 72 | 3 | 69 | 0 | 52,281 |
| **Total** | | **276** | **87** | **187** | **2** | **132,667** |

Every one of the $276$ generator choices fails (and an independent
three-measurement parity-pattern check on the $230$ patterns additionally
obstructs all $15$ choices in $\{5, 20, 28\}$). This proves Proposition 2. $\square$

---

## 4. Dependent flips, support shapes, and proof of the main theorem

### Lemma 3 (`lem:kernels`: three projection kernels)

*Let $W$ be a binary subspace of a product of three vector spaces. If $W$
contains no vector nonzero in all three coordinates, then either one coordinate
projection vanishes or $W$ is a two-dimensional parity plane on three lines.*

*Proof.* The three coordinate kernels cover $W$. If all three are proper, any
two proper subspaces (embedded in hyperplanes) leave at least one quarter of
$W$ uncovered, which a codimension-$\ge 2$ third kernel cannot cover since it
also contains $0$. Thus all three kernels are distinct hyperplanes whose
defining linear forms are dependent (otherwise all three could evaluate to $1$
simultaneously), so they sum to $0$, forcing their joint kernel to be $0$ and
their joint image to be the even-parity plane in $\mathbb{F}_2^3$. $\square$

### Lemma 4 (`lem:XXX`: every full flip has type $\mathrm{X}\mathrm{X}\mathrm{X}$)

*Every full flip in a term check of a seven-term expansion of $F$ has type
$\mathrm{X}\mathrm{X}\mathrm{X}$.*

*Proof.* Suppose a check $P$ of some term has a full flip with at least one
$\mathrm{Y}$ factor. Project onto $-P$ and identify the two members of each
local flip coset ($4$ cosets per block, $64$ coset triples in total). On
every coset triple, $(I - P)F$ is nonzero: for odd total parity the two
amplitudes differ by $\pm i$, while for $\mathrm{X}\mathrm{Y}\mathrm{Y}$ their
real ratio negates on exchanging the two points of one $\mathrm{Y}$ block
(verified for all $64$ triples in `ccz_classes.run_dependent_and_boundary`).

Split terms if needed so six survive. A quotient direction nonzero on all three
blocks would lift (modulo $-P$) to a commuting check of a distinct surviving
term whose flip is independent of $P$ on all three blocks, contradicting
Proposition 2. By Lemma 3, each of the six terms either fixes a coset on some
block (assign it to one such block) or is unassigned and meets at most $4$
coset triples (at most $2$ cosets per block).

- In any $\mathrm{Y}$ block, contracting with the real stabilizer bra supported
  on one coset with entries $f$ kills the Pauli translate by antisymmetry and
  leaves $2 F_2$ up to scale (`cover` contraction check), so each coset needs
  $\ge 4$ terms by $\chi(F_2) = 4$ (`bounds/CCZ-m2-lower-4.json`).
- In an $\mathrm{X}$ block, fixing one computational input in a coset projects
  the remaining two blocks to a signed $\mathrm{Y}\mathrm{X}$ or
  $\mathrm{Y}\mathrm{Y}$ projection of $F_2$, requiring $\ge 4$ terms for
  $\mathrm{Y}\mathrm{X}$ and $\ge 3$ terms for $\mathrm{Y}\mathrm{Y}$ by
  Computation 1(3).

Any block needing $4$ terms per coset can receive at most $2$ assigned terms
(some coset misses any $3$ assigned terms). On the $\mathrm{X}$ block of
$\mathrm{X}\mathrm{Y}\mathrm{Y}$, if $a$ terms are assigned then each of the
$4$ cosets needs $\ge a - 3$ of them, so $4(a-3) \le a \implies a \le 4$. If
$a = 4$, one assigned term sits in each coset and both remaining terms hit all
$4$ $\mathrm{X}$-cosets, so both must fix a $\mathrm{Y}$-coset; at any input of
the $\mathrm{X}$ block, exactly three terms survive and project to a minimum
$\mathrm{Y}\mathrm{Y}$ triple, contradicting Computation 1(3) (every minimum
$\mathrm{Y}\mathrm{Y}$ triple has two full-support decoded columns, which
cannot be confined to fixed $\mathrm{Y}$-cosets).

Hence ordering the blocks gives $a \le 3$, $b, c \le 2$, $a + b + c \le 6$.
Across all $35$ such triples (`ccz_classes.run_dependent_and_boundary`),
$$
(4 - a)(4 - b)(4 - c) > 4(6 - a - b - c),
$$
so the coset triples missed by all assigned terms outnumber those coverable by
the unassigned terms, a contradiction. $\square$

### Support splitting, Lemma 5 (`lem:oneline`), and Lemma 6 (`lem:large`)

Call a term *pinned* if it fixes a computational value on some block (assign it
to one such block; it factors on that cut). By Lemma 3, any unpinned term with
no full direction is a four-point affine parity plane. For any term with a full
direction $h$ and support $t_0 + W$, varying a lift of $h$ by diagonal masks in
$W^\perp$ preserves local evenness (Lemma 4), forcing all three block
components of $h$ into $W$; filling zero blocks of any other direction gives
$W = W_A \oplus W_B \oplus W_C$. As in Lemma 1, the mixed quadratic sign
between two blocks vanishes whenever either has dimension $\ge 2$, so every
block of dimension $\ge 2$ factors, and any term with at least two blocks of
dimension $\ge 2$ is a product of three real stabilizer rays. Call such a
product *large* if all three block dimensions are $\ge 2$; otherwise it is a
*product with one line*.

#### Lemma 5 (`lem:oneline`: excluding products with one line)

*No product with one line occurs.*

*Proof.* Suppose one has its line on $A$. Every other term with a full
direction must have its $A$-directions inside that line (otherwise pick a full
flip outside the line on $A$ and independent partners on $B, C$ in the given
product, then adjust a diagonal mask on $A$ annihilating the line to make the
two checks commute, contradicting Proposition 2). Hence every term using $> 2$
values on $A$ is pinned on $B$ or $C$. Let $m$ terms use $\le 2$ values on $A$.
At each of the $8$ inputs of $A$, at most $3$ of the $7$ terms can vanish by
$\chi(F_2) = 4$ (`bounds/CCZ-m2-lower-4.json`), allowing at most $24$ total
misses, so $6m \le 24$. If $m \le 3$, some $A$-input misses all $m$ terms, and
avoiding the assigned $B, C$ pin values of the remaining terms leaves an
uncovered point. Thus $m = 4$.

None of these $4$ terms can be pinned on $A$ (that would use at least
$7 + 3 \cdot 6 = 25 > 24$ misses), so each uses exactly $2$ values on $A$ and
their four pairs partition $A$, while the other $3$ terms are pinned on $B$ or
$C$ and meet every $A$-input. On each $A$-input, the active term among the $4$
must cover the rectangle outside the $3$ pins (both sides have $\ge 5$ points),
forcing full $B, C$ affine projections (dimensions $1, 3, 3$), hence all four
are products on $A, B, C$. Any of the remaining $3$ pins then gives a fifth
factor on its assigned cut, contradicting Proposition 1. $\square$

#### Lemma 6 (`lem:large`: one or two large products)

*There are one or two large products; every other term is pinned or has four
points.*

*Proof.* Pinned terms cover $\le 64$ points and terms with $\ge 2$ line blocks
cover $\le 32$, so seven such terms cannot cover $512$ inputs; Lemma 5 forces a
large product. By the same diagonal-mask commutation argument as in Lemma 5,
every full-direction term is large and shares identical direction spaces
$W_A, W_B, W_C$ with any other large product.

On equal local directions, the commutation bit of two lifts is the sum of their
quadratic polar forms on the chosen flips (diagonal masks vanish on these
directions). A nonzero alternating form in dimension $3$ takes both values
$0, 1$ on independent pairs, whereas in dimension $2$ the unique nonzero
alternating form takes value $1$ on every independent pair (checked in
`ccz_classes.run_dependent_and_boundary`). To avoid commuting independent
checks (Proposition 2), any two large products must have identical polar forms
on every $3$-dimensional block and differ on an odd number of $2$-dimensional
blocks. Three binary vectors cannot have pairwise odd Hamming distances, so at
most two large products exist. $\square$

### Three restriction arguments and full case analysis

Let $a, b, c$ count the pins assigned to $A, B, C$ and $m$ count the four-point
terms. Removing the assigned pin values leaves a box of side lengths
$\ge 8-a, 8-b, 8-c$ on which only the large products contribute, except at
$\le 4m$ points ($\le 2m$ on any single-coordinate slice).

1. **Products on a box:** If two nonvanishing products agree on a box except at
   fewer points than every face size, then for any two values of one coordinate
   there is a setting of the other two coordinates avoiding all exceptions for
   both values, forcing equal local ratios and hence full agreement on the box.
2. **One ray on a rectangle (`eq:rect`):** If a two-block stabilizer term
   agrees with a nonvanishing product on $S \times T$ ($s = |S|, t = |T|$)
   except at $e$ points with
   $$
   s, t \ge 5, \qquad (s - 4)(t - 4) > e, \qquad e < \min(s, t),
   \tag{5}
   $$
   then at least $5$ rows have $\ge 5$ good entries and one row is clean. Five
   points affinely span $\mathbb{F}_2^3$, forcing full support; dividing each
   of the $5$ rows by the clean row gives a character constant on $\ge 5$
   points (hence everywhere), killing all mixed quadratic terms so the term
   factors and agrees on all of $S \times T$.
3. **Two rays on many slices:** If the sum of two terms on $AC$ is a nonzero
   multiple of $f_A$ on $\ge 5$ $C$-inputs, each slice is one of the $15$
   minimum pairs for $f_A$. Within each term, the fiber direction and sign
   polar form on $A$ are independent of $C$. `ccz_classes.run_dependent_and_boundary`
   verifies that ordered `(direction, polar form)` pairs distinguish all $30$
   ordered pairs of Computation 1(1), so each term has the same $A$-ray on all
   $5$ affinely spanning $C$-slices, forcing constant fiber offset and zero
   mixed sign: both terms factor across $A, C$.

#### Case 1: One large product ($a + b + c + m = 6$, $a, b, c \le 3$ by Proposition 1)

A missing local half would leave $\ge 1 \cdot 5 \cdot 5 = 25 > 4m$ uncovered
points outside pins, so the large product has full support. Every face has
$\ge 25 > 4m$ points, so normalizing its local quadratic signs $g_A, g_B, g_C$
makes them agree with $f$ off the pins. Since any quadratic sign on $\mathbb{F}_2^3$
has product $+1$ over all $8$ inputs while $\prod f = -1$, each block has an
odd number of discrepancies (all at assigned pins), whence $a, b, c \ge 1$.

If a discrepancy has a single assigned term (say on $A$), avoiding $B, C$ pins
satisfies (5) with $s \ge 8-b, t \ge 8-c, e \le 2m$ (verified in
`ccz_classes.run_dependent_and_boundary`), so that term is a product on all
three blocks. Thus every singleton assignment adds a factor on the other two
cuts:
$$
1 + a + [b=1] + [c=1] \le 4
$$
and cyclically, leaving only $(a, b, c) \in \{(1,1,1), (1,2,2), (2,2,2)\}$ up
to permutation (`ccz_classes.run_dependent_and_boundary`).

- **$(1, 1, 1)$:** Divide pointwise by the large product (a local Clifford).
  The target becomes $\prod_i (1 - 2\delta_i)$ and each singleton equals
  $-2\delta_i$ (two full stabilizer phases agreeing on $7$ of $8$ points agree
  everywhere by the weight bound in Lemma 7 below). All $3 \cdot 7 = 21$
  double-discrepancy points need correction, exceeding $3 \cdot 4 = 12$ points
  from $m = 3$ four-point terms.
- **$(1, 2, 2)$:** Distinct pin values on a double block would create an extra
  singleton product and $5$ factors on the other double block's cut; thus each
  block has a unique pin value. The singleton corrects $-2\delta_A$ exactly,
  leaving the unique four-point parity plane ($m = 1$) inside the union of the
  three marked slices. Every covering of a four-point parity plane by three
  coordinate slices has a point covered by each slice alone (checked directly
  in `ccz_classes.run_dependent_and_boundary`), giving a nonzero value at a
  point belonging only to the already-exact singleton slice.
- **$(2, 2, 2)$ with distinct pin values on a block:** At most one block (say
  $A$) can have distinct pin values (else two extra products violate
  Proposition 1 on the third cut). The discrepancy term on $A$ makes the sum
  with the large product equal $f_A g_B g_C$, leaving the second $A$-term inside
  the union of the $B, C$ marked slices without factoring on $B$ or $C$; an
  affine set in that union varying on both blocks has size $2$ (its two slice
  intersections are disjoint parallel hyperplanes with trivial intersection).
  Fixing $B$ at its mark and varying $C$ over the $\ge 6$ inputs outside its
  mark and this two-point term's extra $C$-value leaves the two $B$-terms
  summing to a nonzero multiple of $f_A$, so by the two-ray argument both
  factor on $C$, violating Proposition 1.
- **$(2, 2, 2)$ with all three pin values repeated:** Divide by the large
  product and translate each mark to $0$, making the target $\prod_i(1 - 2\delta_i)$.
  Write the three pinned pairs as $-2\delta_A H_A(B,C)$, $-2\delta_B H_B(A,C)$,
  $-2\delta_C H_C(A,B)$. Each $H_i$ is a sum of two stabilizer terms on six
  qubits equal to $1$ on $D_* = (\mathbb{F}_2^3 \setminus \{0\})^2$. By Lemma 7
  below, each $H_i$ differs from $1$ on at most $7$ of the $14$ points of
  $L \cup R$. At each of the $21$ double-mark points the two active $H_i$ sum
  to $0$, so at least one differs from $1$. All three bounds of $7$ must be
  tight, forcing every exception to equal $-1$, whence Lemma 7 forces
  $H_A(0,0) = H_B(0,0) = H_C(0,0) = -1$. At the triple mark $(0,0,0)$ the three
  terms sum to $-3$ instead of the required $+1$, a contradiction.

#### Case 2: Two large products ($a + b + c + m = 5$, $a, b, c \le 2$)

By Lemma 6 the two products share directions and have at least one
$2$-dimensional block. If two blocks had dimension $2$, avoiding the first
product on one and the second on the other leaves $\ge 2 \cdot 2 \cdot 6 = 24 > 4m$
uncovered points off the pins; hence only $A$ has dimension $2$, on two
complementary affine planes. On each plane the side lengths off the pins are
$\ge 4-a, 8-b, 8-c$, with every face $> 4m$ (`ccz_classes.run_dependent_and_boundary`),
so normalizing local signs gives full agreement off the pins and forces
$b, c \ge 1$ with one discrepancy on $B$ and one on $C$ per plane.

- If $b = 1$, the single $B$-term handles the discrepancy on both planes and
  satisfies (5) on $A \times C$, making it a product on all three blocks. By
  Proposition 1, $a, c \le 1$, so $c = 1$, making the $C$-term a product too
  and forcing $a = 0$; then the $A$-factor of the $B$-term is proportional to
  $f_A$ on all $8$ inputs, contradicting $\chi(f) \ge 2$. Symmetrically $c \ne 1$.
- Hence $b = c = 2$ and $a + m = 1$. If the two $B$-pins are distinct, fix a
  $B$-discrepancy on one plane; its unique term either agrees on both planes
  (forcing a product by (5)) or is nonzero on one plane and zero on the other
  away from pins and $\le 2m$ exceptions, where $\ge 3$ rows with $\ge 5$ good
  $C$-entries plus a clean row force support equal to that plane times $C$ and
  vanishing mixed sign, giving a fifth $C$-factor (contradicting Proposition 1).
  Thus both $B$-marks coincide, and symmetrically both $C$-marks coincide, so
  both large products share the same full factors $g_B, g_C$.
- If $m = 1$ ($a = 0$), the two large products sum to $f_A g_B g_C$, leaving
  one four-point parity plane inside the union of just two marked slices,
  impossible. If $a = 1$ ($m = 0$), the sum differs from $f_A g_B g_C$ only on
  that $A$-pin: a nonzero difference forces the $A$-term to be a product by the
  $7 \times 7$ rectangle test (exceeding the cut bound on $B$), while zero
  difference puts the $A$-term inside the union of the $B, C$ marked slices
  (size $2$ as above), and fixing $B$ at its mark over the $\ge 6$ clean
  $C$-inputs forces both $B$-terms to factor on $C$, again violating
  Proposition 1.

### Lemma 7 (`lem:boundary`: two-ray boundary lemma and flat reduction)

*Let $D_* = (\mathbb{F}_2^3 \setminus \{0\})^2$, $L = (\mathbb{F}_2^3 \setminus \{0\}) \times \{0\}$,
$R = \{0\} \times (\mathbb{F}_2^3 \setminus \{0\})$. If $H = U + V$ is a sum
of two complex multiples of six-qubit stabilizer states with $H = 1$ throughout
$D_*$, then at most $7$ points of $L \cup R$ have $H \ne 1$. Equality ($7$)
occurs only on $L$ or $R$, and if all $7$ values equal $-1$ then $H(0,0) = -1$.*

*Proof and reduction to the $26{,}387$ affine-flat check (`ccz_classes.run_dependent_and_boundary`).*

1. **Agreement on $> 3/4$ of an affine space:** Any nonzero degree-$\le 2$
   Boolean polynomial on an affine space has weight $\ge 1/4$ (a nonconstant
   one has an affine first difference equal to $1$ on at least half the space,
   giving $\ge 1/4$ ones). Hence two full-support stabilizer terms agreeing on
   $> 3/4$ of a space have squared ratio $1$ and then quadratic ratio $1$
   everywhere. Likewise, a sum of two full-support terms equal to a nonzero
   constant on $> 3/4$ of a space equals it everywhere (each summand has
   constant modulus, so on the agreement set at most two ordered pairs of
   values occur, differing by $\pm i$ and distinguished by an affine bit, whose
   stabilizer extension agrees everywhere). Since $|D_*| = 49 > 48 = \frac{3}{4}\cdot 64$,
   this settles the lemma whenever both supports are full (or one summand is $0$).
2. **Interpolation set $N(S)$:** For any proper affine support $S \subsetneq \mathbb{F}_2^6$,
   let $N(S)$ be the points $x \in S \setminus D_*$ where some degree-$\le 2$
   polynomial on $S$ vanishing on $S \cap D_*$ takes value $1$. Evaluating the
   $22$ square-free monomials $m(x)$ of degree $\le 2$ on $\mathbb{F}_2^6$,
   $x \in N(S) \iff m(x) \notin \mathrm{span}_{\mathbb{F}_2}\{m(y) : y \in S \cap D_*\}$.
   Any stabilizer term equal to $1$ on nonempty $S \cap D_*$ has fourth-root
   values $i^\ell (-1)^q$ with $\ell = q = 0$ on $S \cap D_*$, so it equals $1$
   throughout $S \setminus N(S)$.
3. **Reduction to three finite cases:**
   - *Two proper supports (`partition`):* Each has size $\le 32$, and their
     union covers $49$ points; two nonparallel hyperplanes cover only $48$, so
     they are complementary hyperplanes $S, S^c$, and all exceptions lie in
     $N(S) \cup N(S^c)$.
   - *One full support $U$ and one proper support $S$:*
     - If $S \cap D_* = \varnothing$ (`disjoint`), then $U = 1$ everywhere by
       $> 3/4$ agreement, and all exceptions lie in $S$.
     - Otherwise $U = 1$ on $D_* \setminus S$ (hence takes fourth-root values),
       and on $S \cap D_*$ the constant $|1 - U|$ is $2$ or $\sqrt{2}$:
       - If $|1 - U| = 2$ (`sign`), then $U = (-1)^q$ with quadratic $q$
         agreeing with $[x \in S]$ on $D_*$ (unique by the $1/4$ weight bound)
         and $V/2 = 1$ on $S \cap D_*$, so exceptions lie in
         $N(S) \cup \{x : q(x) \ne [x \in S]\}$.
       - If $|1 - U| = \sqrt{2}$, then $U = \pm i$ on a hyperplane $T$ with
         $T \cap D_* = S \cap D_*$ ($\ge 17$ points), forcing $S = T$; on $S$
         writing $U = i(-1)^q$, $V = (1-i)i^\ell(-1)^r$ gives $\ell = q$ and
         $r = 0$ on $S \cap D_*$, reducing to the same bound
         $N(S) \cup N(S^c)$ as `partition`.
4. **Exhaustive enumeration over all $26{,}387$ affine flats:** Enumerating all
   $64 + 2016 + 10416 + 11160 + 2604 + 126 + 1 = 26{,}387$ affine flats of
   $\mathbb{F}_2^6$ (checked against the exact Gaussian binomial formula) and
   solving the $22$-monomial linear systems over $\mathbb{F}_2$ yields:
   - `disjoint`: `{0: 1, 1: 28, 2: 91, 3: 14, 4: 14, 7: 2}`
   - `partition`: `{0: 98, 7: 28}`
   - `sign`: `{0: 1967, 3: 294, 4: 392, 6: 49, 7: 42}`
   No support exceeds $7$ exceptions in $L \cup R$. In every case of $7$, the
   code verifies that the $7$ points equal $L$ or $R$ and that $S$ either
   contains the entire axis ($L \cup \{0\}$ or $R \cup \{0\}$) or is disjoint
   from it. Hence on that $8$-point axis each summand is either $0$ or full
   support; if $H = -1$ at all $7$ punctured points, agreement on $7 > 6 = \frac{3}{4}\cdot 8$
   points forces $H(0, 0) = -1$. $\square$

Together, Propositions 1 and 2, Lemmas 3–7, and the Case 1 / Case 2 exhaustion
exclude every seven-term decomposition of $|\mathrm{CCZ}\rangle^{\otimes 3}$,
proving $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$. $\square$

---

## 5. Soundness of pruning rules and finite-field bounds

Every filter and work budget in the C++ and Python code is strictly one-sided:
a candidate is rejected only when an exact algebraic obstruction holds; any
work limit conservatively retains the candidate.

1. **$\mathbb{F}_9$ and $\mathbb{F}_{13}$ four-qubit two-term tables (`core.hpp:fast4`, `make`, `make13`).**
   If $w \in \mathbb{Z}[i]^{16}$ has rank $\le 2$, every single-qubit Pauli
   projection onto three qubits (`bit in {8,1,4}`, `phase in {0..5}`) lies in
   the $\mathbb{C}$-span of at most two of the $1080$ three-qubit stabilizer
   rays $r_1, r_2 \in \{0, \pm 1, \pm i\}^8$. Every nonzero $2 \times 2$ minor
   of $\{0, \pm 1, \pm i\}$ has Gaussian norm in $\{1, 2, 4\}$, so Cramer's
   rule gives coefficients in $\mathbb{Z}[i][\tfrac{1}{2}]$. Both $3$ (inert in
   $\mathbb{Z}[i]$, quotient $\mathbb{F}_9$) and the prime ideal
   $\mathfrak{p} = (3 + 2i)$ above $13$ ($3 + 2\cdot 5 = 13 \equiv 0$, quotient
   $\mathbb{F}_{13}$) are coprime to $2$, so every two-term span reduces into
   `table` ($14{,}088{,}001$ entries, including $0$ via $x=1, y=2, i=j$) and
   `table13` (projective $\mathbb{F}_{13}^8$, including $0$ via `table13[0] |= 1`).
2. **Recursive subspace filter `check<n, P>` and `canbethree` (`core.hpp`).**
   Any $n$-qubit stabilizer group of order $2^n$ intersects every $(n+k)$-dimensional
   subspace of $\mathbb{F}_2^{2n}$ in a subgroup of dimension $\ge k$.
   `Partial<n>::extend` checks incremental existence of a $k$-dimensional
   commuting subgroup inside the first $2^{n+k}$ labels of `test_order<n>`.
   Hitting any pool cap (`150/240/500`, `26/700/300`, `3000`) or `budget = 30000`
   conservatively returns **`true`**.
3. **Real four-qubit $\mathbb{F}_3$ and $\mathbb{F}_5$ tables (`real.hpp:filter`, `prepare`).**
   By the same $2 \times 2$ minor bound (denominators are powers of $2$,
   invertible mod $3$ and mod $5$), every real two-term four-qubit span reduces
   into `pass3` (over all pairs of the $4320$ real four-qubit rays) and `pass5`
   (over the $307$ nonnegative indicator rays paired with all $4320$ rays,
   hashed modulo the linear-sign Reed-Muller syndrome `cosets[s][syn[e]]`).
4. **Conservative undecided retention (`stage_real`, `stage_joint residual`).**
   In `stage_batch`, hitting `nr >= 1900`, `g.found.size() >= 320`,
   `Match::budget = 3000000`, `found.size() > 2000`, or a zero Cramer
   coefficient marks the orbit undecided (`frames -1`). In `lifts`, all $509$
   undecided orbits (and any orbit exceeding `budget = 1000000`) remain
   unbanned (`'1'`) in `remaining{id}.txt` and are then excluded by
   `stage_joint residual`.
5. **Prime-field moduli and Hadamard bounds.**
   - `core.hpp:checkspan` and `ccz_cut.check_local_rays_and_spans`:
     $p = 1000033 > 4^4$ ($350504^2 \equiv -1 \pmod p$); used as a necessary
     condition to exclude spans (surviving triples in `stage_cut.cpp:pairs_mod`
     are solved over $\mathbb{Z}$ by exact integer Cramer determinants).
   - `core.hpp:findspan` and `real.hpp:span`: $p = 65537 > 5^5 = 3125$
     ($256^2 \equiv -1 \pmod{65537}$); used strictly as a necessary condition
     for five-term / four-term linear spans (random $16$-row projection can
     only add false positives; every surviving match is verified over $\mathbb{Q}$
     or $\mathbb{Z}$).
   - `ccz_cut.run_cut_exclusions`: $P_{\mathrm{cut}} = 998244353 > 8^8$
     (primality checked by trial division; $3^{(p-1)/4} \bmod p = \sqrt{-1}$)
     and $P_{\mathrm{joint}} = 2^{64} - 2^{32} + 1 > 14^{14}$ (primality
     certified by Lucas's test on $2^{32}\cdot 3\cdot 5\cdot 17\cdot 257\cdot 65537$
     with primitive root $7$; $7^{(p-1)/4} \bmod p = \sqrt{-1}$). By Hadamard's
     bound, every nonzero minor of order $\le 8$ (resp. $\le 14$) of
     $\{0, \pm 1, \pm i\}$ entries has squared norm $\le 8^8 < P_{\mathrm{cut}}$
     (resp. $\le 14^{14} < P_{\mathrm{joint}}$), so all rank tests over
     $\mathbb{F}_p$ agree with exact rank over $\mathbb{C}$.

---

## 6. Stage-to-file verification map

| Stage | Module / binary | What is verified and asserted |
|---|---|---|
| 0 | `cert_ccz_m3_rank8.py`, `stage_joint dump_cube` | Compiles the $3$ C++20 binaries (`#undef NDEBUG` before `<cassert>`); checks C++ `cube()` and Python `f_cube()` directly against `stabrank_verify.target_vector("CCZ", 3)` at all $512$ entries |
| 1 | `stage_cut` (`local_blocks`, `pairs`, `cats`), `ccz_cut.py` | $1080$ 3-qubit rays, $30$ aligned, `lem:UV` $5$-element enumeration (`1, 58, 1711, 3992, 2556, 0`), $15$ one-copy spans; $56$ CS + $28$ O projections; $44$ `CCC/CCO/COO` bounds ($\ge 6$); all $9$ `pairs` jobs (`hit` and `lifts`); $39453$ four-term $F_2$ identities ($27556$ scaled rays, `0` misaligned product factors); $424$ product-cut orbits & $15168$ joint line tests (`0` survivors, Lucas primality of $2^{64}-2^{32}+1$) |
| 2 | `ccz_classes.py`, `stage_joint verify_sym` | Dynamic generation of $877$ joint orbits & $30$ independent classes ($6{,}473{,}908{,}224$ outcomes); Clifford-automorphism & target-invariance verification of all $6{,}384$ symmetry maps across all $30$ classes; dependent-flip inequalities (`XYY`, rigidity of $30$ pairs, parity planes) & all $26{,}387$ affine flats of $\mathbb{F}_2^6$ with exact `disjoint/partition/sign` histograms |
| 3 | `stage_joint` (`lower`, `lower28`, `proof_batch`), `ccz_orbits.py` | Rank $\ge 5$ on all $7$ key classes; `lower5.bits` ($72$) & `lower28.bits` ($26$); exact per-class verification of all $26$ classes ($19$ cover-excluded, $5$ span-excluded, $2$ candidates in classes $5$ & $28$); exact $\mathbb{Q}$-verification of the unique $5$-column spans in classes $5$ & $28$ |
| 4 | `stage_joint` (`odd_batch`, `residual`), `stage_real` (`stage_batch`, `lifts`), `ccz_orbits.py` | $1649$ odd reps excluded in `{1,6,12,20}`; exact per-class six-qubit counts across all $2069$ orbits ($784$ empty, $776$ framed, $509$ undecided); all $4$ residual masks excluded; lifts & symmetry orbit closure (`1: 28->307/24`, `6: 83->1456/63`, `12: 0`, `20: 3->20/3`) |
| 5 | `ccz_final.py` (`run_extension_proof`) | Primary non-circular phased extension proof across all $276$ generator choices in `{5, 20, 28} -> {6} -> {1}` ($87$ no-lift, $187$ first-outcome, $2$ second-outcome, $132{,}667$ phased sums tested, $0$ extensions) + $230$-pattern triple obstruction ($15$ choices) |

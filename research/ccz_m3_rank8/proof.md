# Exact lower bound $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$

This document is the self-contained mathematical proof and verification map for
`bounds/CCZ-m3-lower-8.json`, establishing that the exact complex stabilizer
rank of three copies of the three-qubit controlled-$Z$ magic state
$|\mathrm{CCZ}\rangle = 8^{-1/2}\sum_{a,b,c \in \mathbb{F}_2} (-1)^{abc}|abc\rangle$
satisfies $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$. Together with the
explicit eight-term product witness in `bounds/CCZ-m3-upper-8.json`, this
settles $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) = 8$, matching the trivial
product upper bound $2^3 = 8$.

The proof uses $\chi(|\mathrm{CCZ}\rangle) \ge 2$ (`bounds/CCZ-m1-lower-2.json`)
and $\chi(|\mathrm{CCZ}\rangle^{\otimes 2}) \ge 4$ (`bounds/CCZ-m2-lower-4.json`)
as cited prerequisites and rebuilds every remaining finite classification and
exclusion from scratch in exact integer, Gaussian-integer ($\mathbb{Z}[i]$),
and prime-field arithmetic, with zero floating-point margins and zero stored
search outputs.

---

## 1. Convention and local Clifford equivalence

Applying the local Clifford operator $X^{\otimes 3}$ to $|\mathrm{CCZ}\rangle$
moves the unique minus sign from $|111\rangle$ to $|000\rangle$:
$$
f(x) = (-1)^{[x=0]} \in \{\pm 1\} \quad (x \in \mathbb{F}_2^3), \qquad
F(x_1, x_2, x_3) = f(x_1) f(x_2) f(x_3) \quad (x_1, x_2, x_3 \in \mathbb{F}_2^3).
$$
Because $X^{\otimes 9}$ is local Clifford, $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) = \chi(F)$.
Stage 0 of `verify_challenge/cert_ccz_m3_rank8.py` verifies exact symbolic
equality $16\sqrt{2}\,(X^{\otimes 9}|\mathrm{CCZ}\rangle^{\otimes 3})_i = F(i)$
at all $512$ basis indices against `stabrank_verify.target_vector("CCZ", 3)`.

The affine bijection group $\mathrm{AGL}(3,2)$ of order $1344$ acts on
$\mathbb{F}_2^3$; each $g \in \mathrm{AGL}(3,2)$ shifts the minus sign at $0$
to $g(0)$ and is restored to $f$ by a diagonal Pauli correction, yielding $1344$
Clifford symmetries fixing the ray $f$ (up to global sign). Together with the
$3! = 6$ permutations of the three three-qubit blocks $A, B, C$, this gives a
symmetry group $G_{\mathrm{sym}}$ of order $6 \cdot 1344^3$ preserving the ray
$F$.

---

## 2. Measurement rule and proof architecture

Suppose for contradiction that $F = \sum_{j=1}^7 c_j |\phi_j\rangle$ is a
seven-term complex stabilizer decomposition on nine qubits. Each normalized
stabilizer state $|\phi_j\rangle$ is fixed by a maximal commuting signed Pauli
group $S_j$ of order $2^9 = 512$.

**Basic measurement reduction.** If a non-identity Hermitian signed Pauli $P$
stabilizes $|\phi_j\rangle$ ($P|\phi_j\rangle = +|\phi_j\rangle$), then the
orthogonal projector $\Pi_{-P} = \frac{1}{2}(I - P)$ annihilates $|\phi_j\rangle$
while preserving the stabilizer property of every other term. After decoding
$P$ onto one qubit and discarding that qubit, the projected target $F_{-P}$ on
eight qubits has stabilizer rank at most $6$. More generally, if two commuting
non-identity signed Paulis $P \in S_1$ and $Q \in S_2$ stabilize two distinct
terms (with $Q \notin \{\pm I, \pm P\}$), then $\Pi_{-P}\Pi_{-Q} F$ on seven
qubits has stabilizer rank at most $5$ (and at most $4$ if $P$ and $Q$ stabilize
a third term, or if $P Q$ stabilizes a third term).

The proof splits into three exhaustive parts:

1. **Cut bound (Section 3):** No seven-term expansion of $F$ can have five
   terms that factor across any $(3,6)$ block cut $A|BC$ (nor four terms with
   certain pinned supports). Consequently, at most four terms can factor on any
   single block.
2. **Independent local flips (Section 4):** No seven-term expansion can contain
   two distinct terms stabilized by commuting Paulis $P \in S_1, Q \in S_2$
   whose $X$-components are linearly independent on all three blocks $A, B, C$
   (local flip dimensions $(2,2,2)$).
3. **Dependent local flips and support exhaustion (Section 5):** If no pair of
   distinct terms admits commuting checks with local flip dimensions $(2,2,2)$,
   the remaining support structures force either one or two large product terms
   across blocks, contradicting either the cut bound or exact amplitude
   equations via the two-ray boundary lemma over $\mathbb{F}_2^6$.

---

## 3. Cut bound: excluding five terms factoring on one block

**Proposition 1 (Cut bound).** *No seven-term stabilizer decomposition of $F$
has five terms that factor across a $(3,6)$ cut $A|BC$.*

*Proof outline.* Suppose five terms factor as $|a_r\rangle_A \otimes |b_r\rangle_{BC}$
($r=1,\dots,5$) and the remaining two terms $u_1, u_2$ may be entangled across
$A|BC$.

1. **One-copy classification (`ccz_cut.check_local_rays_and_spans`).** On three
   qubits there are $1080$ stabilizer rays, of which $30$ are aligned
   (proportional to $f$ on their support). Every two-ray span of $f$ has
   support-size pair $(1,8)$ ($8$ spans) or $(4,4)$ ($7$ spans), giving $15$
   two-term decompositions of $f$ in total.
2. **Three-block auxiliary lower bounds (`stage_cut local_blocks`,
   `ccz_cut.check_local_projections_and_aux`).** Measuring a single non-diagonal
   Pauli on one three-qubit block projects $f$ onto either a two-qubit
   controlled-$S$ state $C$ ($56$ odd signed Paulis) or a two-qubit binary
   clause $O$ of support size $3$ ($28$ even signed Paulis). When a single
   product block remains unmeasured and a check acts across the other blocks,
   six-qubit rank bounds on the three auxiliary product states $CCC, CCO, COO$
   bound the remaining rank. Modulo local symmetries, all $2(15^3 - 3^3) = 6696$
   non-diagonal signed Paulis on each of $CCC, CCO, COO$ reduce to $6, 16, 22$
   representatives ($44$ total). Every representative is verified to admit no
   five-qubit four-term decomposition (`groups < 5000`, `checkspan<5>` false
   modulo $p = 1000033 > 4^4$), proving $\chi(CCC), \chi(CCO), \chi(COO) \ge 4$.
3. **Two-copy four-term classification (`stage_cut pairs`,
   `ccz_cut.classify_four_term_lifts`, `stage_cut cats`).** Any four-term
   decomposition of $|\mathrm{CCZ}\rangle^{\otimes 2}$ is either a product
   refinement of the $15$ one-copy pairs ($6525$ decompositions) or contains at
   least one entangled term carrying an odd local Pauli on both blocks. Exhausting
   all commuting-pair lifts modulo $\mathrm{AGL}(3,2)^2$ produces exactly $1152$
   signed-pair lifts in $4$ shapes, generating $32928$ entangled decompositions
   ($9408$ with one entangled term, $23520$ with two) and $39453$ four-term
   decompositions of $|\mathrm{CCZ}\rangle^{\otimes 2}$ in total, spanning
   $27556$ distinct scaled terms (each appearing with a unique scaling). In
   particular, when a three-qubit bra $\langle t|$ on $A$ with $\langle t|f\rangle \ne 0$
   kills three of the five product terms, the remaining four terms on $BC$ must
   belong to this $39453$-element catalog, forcing the remaining two surviving
   product terms to carry real positive/aligned factors and constraining the
   $A$-side spans of $u_1, u_2$.
4. **Excluding all five-factor cuts (`ccz_cut.run_cut_exclusions`).**
   - *Five product terms:* Across the $926$ three-qubit stabilizer bras
     overlapping $f$, orbit-reduced search over the $30$ aligned rays and all
     $1080$ rays yields $424$ five-product orbits ($392$ with $4$ aligned rays,
     $32$ with $5$ aligned rays; $0$ lacking a common killing triple). Testing
     normalized projections, real-span consistency, and rank compatibility
     modulo $p = 998244353 > 8^8$ leaves **0** surviving triples `(c, i, j)`.
   - *Entangled-line terms:* Including two-point line factors yields $812$,
     $3360$, and $2044$ multisets with $1, 2, 3$ lines ($0$ with $4$ or $5$
     lines). Modulo local symmetries and single-side code/rank filters, only
     $1 + 5 + 3 = 9$ single-side configurations survive. Combining pairs on
     both sides tests all $9216 + 5760 + 192 = 15168$ joint $64$-entry rank
     conditions modulo $p = 2^{64} - 2^{32} + 1 > 14^{14}$, with **0** passing.

---

## 4. Independent local flips: exhausting all 30 global classes

**Proposition 2 (Independent-flip exclusion).** *In any seven-term
decomposition of $F$, no two distinct terms admit commuting signed checks
$P \in S_1, Q \in S_2$ whose $X$-masks are linearly independent on all three
blocks $A, B, C$.*

### 4.1 Symmetry reduction to 30 classes (`ccz_classes`)

Every ordered pair of commuting non-identity signed Paulis $(P, Q)$ modulo
$\langle P, Q \rangle$ and $G_{\mathrm{sym}}$ falls into one of $877$ canonical
joint orbits summing to $\frac{4}{6}(2^{18}-1)(2^{17}-2)$ signed joint
outcomes. Exactly **30** orbits have local flip dimensions $(2,2,2)$ on
$(A,B,C)$, accounting for all $2688^3/3 = 6{,}473{,}908{,}224$ independent-flip
joint outcomes ($18$ odd-expectation classes carrying $3/4$ of the mass and
$12$ real classes carrying $1/4$). Applying a fixed local affine change of
coordinates puts every class into standard flip form $x_P = 73 = (1,1,1)_8$ and
$x_Q = 146 = (2,2,2)_8$, parameterized by packed $Z$-and-sign masks $(u, v)$.

### 4.2 Stage 3: Seven rank-$\ge 5$ bounds and initial 26-class exclusion

1. **Lower bound $\ge 5$ on seven key classes (`stage_joint lower`, `lower28`).**
   For the seven real classes $\{0, 1, 5, 6, 12, 20, 28\}$, every non-identity
   seven-qubit signed Pauli $R$ is tested for whether the six-qubit reduced
   state $\Pi_{-R} F_{P,Q}$ can have rank $\le 3$ (`canbethree`, Section 6.2).
   No maximal commuting group of $128$ allowed labels exists in any of the seven
   classes (`groups == 0`), proving $\chi(F_{P,Q}) \ge 5$ for all seven. For
   classes $5$ and $28$, the allowed rank-$\le 3$ label bitmasks (`lower5.bits`
   with $72$ labels; `lower28.bits` with $26$ labels) are saved to prune
   shared-check pairs in the five-term span search (if two terms in a five-term
   sum share a signed check $R$, $\Pi_{-R}$ kills both and leaves rank $\le 3$).
2. **All 26 classes outside $\{1, 6, 12, 20\}$ (`stage_joint proof_batch`).**
   For each of the $26$ classes, `makeorbits(u, v)` reduces the $32766$
   seven-qubit signed Paulis under the exact target stabilizer subgroup
   `sym_{u}_{v}.bin`. Each orbit representative is tested by `check6_profile`
   for whether the six-qubit reduced state can have rank $\le 4$ (Section 6.1).
   The $26$ classes split cleanly:
   - **19 classes** are excluded directly by support covering ($5 \cdot \max_g |\mathrm{supp}(g)| < |\mathrm{supp}(F_{P,Q})|$).
   - **5 classes** ($0, 11, 14, 19, 24$) pass the cover bound but admit **0**
     five-term spans modulo $p = 65537$ (`Sparse span excluded.`).
   - **2 classes** ($5$ and $28$) admit a unique orbit of candidate five-term
     spans (`all5.out`, `all28.out`), verified over $\mathbb{Q}$ (`ccz_orbits`):
     coefficients $(-2,-2,-1,-1,-8)$ on support sizes $(32,32,128,128,1)$ for
     class $5$, and $(-1,-1,-1,-1,-8)$ on support sizes $(128,128,128,128,1)$
     for class $28$.
3. **Obstructions for classes 5 and 28 (`stage_ext check5`, `extension28`).**
   Any seven-term lift of a five-term projected solution must assign each of
   the five projected terms to one of its Pauli translates (or $0$) on the other
   three joint outcomes of $\langle P, Q \rangle$, leaving a residual that is a
   sum of the two killed terms (at most one stabilizer ray on each of the two
   outcomes where one of $P, Q$ kills its term). Exhausting all translates
   proves:
   - Class $5$: `check5` finds $0$ valid single-ray extensions on all three
     opposite outcomes $d \in \{0, 1, 2\}$ (and $902$ on the control $d = 3$).
   - Class $28$: `extension28` checks all $15$ active-subset masks across all
     Pauli sign characters ($6{,}371{,}348$ candidate checks each) and finds $0$
     matches on both opposite outcomes $0$ and $1$ (and $1283$ on the control
     outcome $3$).

### 4.3 Stage 4: Real classes $\{1, 6, 12, 20\}$ via six-qubit exhaustion and lifts

Because classes $1, 6, 12, 20$ have real targets $F_{P,Q} \in \mathbb{Z}^{128}$:
1. **Odd-label exclusion (`stage_joint odd_batch`).** Every odd seven-qubit
   Pauli orbit representative ($136, 311, 402, 800$ representatives in classes
   $1, 6, 12, 20$; $1649$ total) fails the complex rank-$\le 4$ test
   `check<6, 2>`, so no term in any five-term expansion of $F_{P,Q}$ can carry
   an odd signed check. Every term is therefore a **real** stabilizer state.
2. **Real six-qubit branch exhaustion (`stage_real stage_batch`).** Across the
   $216 + 411 + 518 + 924 = 2069$ even seven-qubit Pauli orbit representatives,
   `checkreal<5>` filters all five-qubit real projections (using exact
   $\mathbb{F}_3$ and $\mathbb{F}_5$ four-qubit two-term tables, Section 6.3).
   Whenever fewer than $1900$ labels and fewer than $320$ six-qubit real rays
   survive and the four-term match search finishes within budget ($3\times 10^6$
   steps, $\le 2000$ matches, all exact Cramer coefficients nonzero), the
   complete list of exact four-term six-qubit frames is recorded. Of the $2069$
   orbits: **$784$** have complete empty lists, **$776$** have complete nonempty
   lists, and **$509$** are conservatively marked **undecided** (`frames -1`).
3. **Exact five-term lifts and conservative residual exclusion (`stage_real lifts`,
   `stage_joint residual`, `ccz_orbits.reduce_orbits`).**
   - Every complete empty orbit is banned; every complete nonempty orbit whose
     four-term frames lift to seven qubits within the combination budget
     ($10^6$) emits all exact five-term seven-qubit sums and is then banned (any
     five-term sum containing a ray with that check has already been enumerated).
   - Every undecided orbit (from `stage_batch` or exceeding the lift budget) is
     **retained as allowed (`'1'`)** in `remaining{id}.txt`.
   - `stage_joint residual` then proves that the retained residual masks admit
     **no** five-term seven-qubit span (`Sparse span excluded.` for classes $1, 6$;
     `cover excluded` for classes $12, 20$).
   - Class $12$ emits **$0$** five-term solutions. Reducing all emitted
     solutions under exact target symmetries yields:
     - Class $1$: $307$ solutions $\to$ **$24$** orbits,
     - Class $6$: $1456$ solutions $\to$ **$63$** orbits,
     - Class $20$: $20$ solutions $\to$ **$3$** orbits.

### 4.4 Stage 5: Branch obstructions for all 90 remaining orbits and 276-case cross-check

1. **Class 1 ($24$ orbits: `densebranch`, `sparsebranch`, `verify_simultaneous_orbit10`).**
   - Orbit $14$ (dense, supports $128,128,32,32,1$): `densebranch` finds $0$
     hits and $0$ free-complement passes on all three opposite outcomes $1,2,3$
     (control outcome $0$ has $1$ hit).
   - The other $23$ orbits (sparse, support $64$ plus small terms of total
     support $\le 25$): `sparsebranch` proves $22$ orbits have at least two
     impossible opposite outcomes (`hits == 0`), while orbit $10$ has
     `hits = [1, 1, 0]` on branches $(1, 2, 3)$. `verify_simultaneous_orbit10`
     combines the unique hits on branches $1$ and $2$ and verifies across all
     sign and translate choices that $0$ simultaneous matches exist on branch $3$.
2. **Classes 6 and 20 linear section sieve (`ccz_final.check_compatible_classes`,
   `generate_sieve_input`, `stage_ext sieve`) + Class 20 dense control.**
   For any remaining five-term solution in classes $6$ or $20$, choosing two
   generators $(g_a, g_b)$ of $\langle P, Q \rangle$ constrains every ray's
   lifted stabilizer group to avoid already-excluded independent classes
   (`compatible == [6, 12, 20]`). Only $83$ feasible `(orbit, a, b)` bases
   survive in class $6$ and $4$ in class $20$. `stage_ext sieve` exhausts the
   two opposite branches of every feasible basis without hitting `maxmatches`
   (`!stopped`), obtaining `hits == 0` or `joint == 0` on all $83 + 4 = 87$
   cases. Independently, `densebranch` excludes all $3$ orbits of class $20$
   directly on branches $1$ and $3$.
3. **Independent 276-case cross-check (`ccz_final.run_crosscheck`).** Across
   all $92$ projected orbits in the five surviving classes ($1:24, 5:1, 6:63,
   20:3, 28:1$), all $3 \times 92 = 276$ generator pairs are independently
   excluded both by local three-measurement parity profiles ($230$ profiles,
   all $15$ choices in $\{5, 20, 28\}$ obstructed) and by cascading
   separate-extension tests excluding $\{5, 20, 28\}$, then $\{6\}$, then $\{1\}$.

This completes the proof of Proposition 2.

---

## 5. Dependent local flips and support exhaustion

When no pair of distinct terms has commuting checks with local flip dimensions
$(2,2,2)$ (Proposition 2), the $28$-element connected local expectation support
(`ccz_classes.run_field_checks`) and the polar-form / rigidity / boundary
lemmas (`ccz_classes.run_dependent_and_boundary`) force the seven terms to
include one or two large product terms:

1. **Two-ray boundary lemma (`boundary`).** Enumerating all $26{,}387$ affine
   flats of $\mathbb{F}_2^6$ (verified against the exact Gaussian binomial
   counts: $64, 2016, 10416, 11160, 2604, 126, 1$) proves that for any affine flat $S \subsetneq \mathbb{F}_2^6$ and
   any quadratic sign function determined on the interior grid
   $D = \{(x,y) : x \ne 0, y \ne 0\}$, at most $7$ points on the boundary axes
   $U = L \cup R$ can disagree or remain unconstrained; equality ($7$ points)
   occurs only when an entire axis $L \cup \{0\}$ or $R \cup \{0\}$ has
   constant membership in $S$.
2. **Dependent-flip obstructions (`dependent`).**
   - `XYY` cover counts ($(4-a)(4-b)(4-c) > 4m$) and the $64$ `XYY` support
     triples exclude odd-weight dependent patterns.
   - Alternating bilinear forms in dimensions $2$ and $3$, together with the
     exact rigidity of all $30$ ordered one-copy two-term pairs (uniquely
     distinguished by support directions and polar forms), classify all
     small-support terms.
   - Pin-count, rectangle, and four-point parity-plane covering inequalities
     leave only pin configurations $\{(1,1,1), (1,2,2), (2,2,2)\}$ for one
     large product and force identical full factors for two large products,
     each of which either forces five terms to factor on one cut (contradicting
     Proposition 1) or violates exact amplitude equations on the parity plane.

Hence no seven-term complex stabilizer decomposition of $|\mathrm{CCZ}\rangle^{\otimes 3}$
exists, proving $\chi(|\mathrm{CCZ}\rangle^{\otimes 3}) \ge 8$.

---

## 6. Soundness of every pruning rule and finite-field bound

Every filter and search budget in the C++ and Python code is strictly
**one-sided** (sound): a state or configuration is rejected only when an exact
algebraic obstruction holds; any budget limit or cap conservatively **retains**
the candidate.

1. **$\mathbb{F}_9$ and $\mathbb{F}_{13}$ four-qubit two-term tables (`core.hpp:fast4`, `make`, `make13`).**
   If a four-qubit vector $w \in \mathbb{Z}[i]^{16}$ has stabilizer rank $\le 2$,
   then every single-qubit Pauli projection of $w$ onto three qubits (tested
   over `bit in {8, 1, 4}` and all $6$ single-qubit $X/Y/Z$ projections
   `phase in {0..5}`) must lie in the span of at most two of the $1080$
   three-qubit stabilizer rays over $\mathbb{C}$. Reducing $\mathbb{Z}[i]$
   modulo $3$ ($\mathbb{Z}[i]/(3) \cong \mathbb{F}_9$, where $3$ is inert) or
   modulo a prime ideal above $13$ ($5^2 + 1 \equiv 0 \pmod{13}$, mapping
   $a + bi \mapsto a + 5b \pmod{13}$) maps every two-term $\mathbb{Z}[i]$-span
   into the precomputed exact image tables `table` ($14{,}088{,}001$ entries
   over $\mathbb{F}_9^8$) and `table13` (projective $\mathbb{F}_{13}^8$ table).
   *Soundness:* Because $w, r_1, r_2 \in \mathbb{Z}[i]^8$ and every nonzero $2 \times 2$
   minor of entries in $\{0, \pm 1, \pm i\}$ has Gaussian norm in $\{1, 2, 4\}$,
   Cramer's rule gives $c_1, c_2 \in \mathbb{Z}[i][\tfrac{1}{2}]$ whenever
   $w = c_1 r_1 + c_2 r_2$ over $\mathbb{C}$. Both $3$ and the prime ideal
   $\mathfrak{p} = (3 + 2i)$ above $13$ ($3 + 2\cdot 5 = 13 \equiv 0$) are
   coprime to $2$, so $c_1, c_2$ reduce cleanly modulo $3$ and modulo
   $\mathfrak{p}$, and the zero vector is present in both `table` ($x=1, y=2, i=j$)
   and `table13` (`table13[0] |= 1`). A table miss is therefore a rigorous proof
   that $\chi(w) > 2$.
2. **Recursive necessary condition `check<n, P>` and `canbethree` (`core.hpp`).**
   For a state $w$ on $n$ qubits to have rank $\le n - 2$ (for `check`: $6 \to 4$,
   $5 \to 3$, $4 \to 2$; for `canbethree`: $6 \to 3$, $5 \to 2$), some term's
   $n$-qubit stabilizer group $S$ ($|S| = 2^n$) must consist entirely of signed
   Paulis $P$ whose opposite-branch projection $\Pi_{-P} w$ has rank $\le n - 3$.
   Because any $2^n$-element Lagrangian subgroup $S$ meets every
   $(n+k)$-dimensional subspace of $\mathbb{F}_2^{2n}$ in a subgroup of
   dimension $\ge k$, `Partial<n>::extend` checks incremental existence of a
   $k$-dimensional commuting subgroup inside the first $2^{n+k}$ labels of a
   random full-rank basis `test_order<n>`. Whenever a pool cap (`150/240/500`,
   `26/700/300`, `3000`) or the recursion `budget = 30000` is exceeded,
   `test_rank` / `canbethree` returns **`true`** (conservatively keeping the
   label). It returns `false` **only** when `extend` exhaustively proves no
   such commuting subgroup exists.
3. **Real four-qubit $\mathbb{F}_3$ and $\mathbb{F}_5$ tables (`real.hpp:filter`, `prepare`).**
   If a real four-qubit vector $w \in \mathbb{Z}^{16}$ is a real two-term
   stabilizer sum $u r_1 + v r_2$ ($r_1, r_2$ among the $4320$ real four-qubit
   stabilizer rays), then modulo $3$ every non-trivial combination reduces
   (up to global sign, both signs inserted) to $r_1 \pm r_2 \pmod 3$ (`pass3`),
   and modulo $5$ every pair reduces up to sign-flipping one ray to a
   nonnegative indicator (`inds`, $307$ rays) plus $v r_2$ with
   $u \in \{1,2\}, v \in \{0,\pm 1,\pm 2\}$, hashed into `pass5` modulo the
   Reed-Muller linear-sign syndrome `cosets[s][syn[e]]` (which is invariant
   under multiplying by a linear sign character $(-1)^{z\cdot x}$). Since $0$
   is inserted ($r_1 - r_1 = 0$ in `pass3`; $u a + (-u) a = 0$ in `pass5`,
   checked via `assert(filter(a))` and $w=0$ mapped to `0`), a miss in `pass3`
   or `pass5` proves real rank $> 2$.
4. **Conservative undecided handling in `stage_real` (`stage_batch`, `lifts`) and `residual`.**
   In `stage_batch`, whenever `nr >= 1900`, `g.found.size() >= 320`, `Match`
   exceeds `budget = 3000000` or `found.size() > 2000`, or an exact four-term
   solution has a zero coefficient (rank $\le 3$), the orbit records
   `frames -1` (undecided). In `lifts`, every `frames -1` orbit and every
   orbit exceeding `budget = 1000000` combinations remains **unbanned (`'1'`)**
   in `remaining{id}.txt`. Only orbits with a complete zero-solution search or
   an exhaustively lifted solution list are banned, and `stage_joint residual`
   then proves no five-term span can be built solely from the remaining unbanned
   labels.
5. **Prime-field moduli and Hadamard determinant bounds.**
   - `span.h` and `ccz_cut.check_local_rays_and_spans`: $p = 1000033 \equiv 1 \pmod 4$
     is prime (`350504^2 + 1 == 0 mod p`) and exceeds Hadamard's bound $4^4 = 256$
     for $4 \times 4$ matrices of Gaussian units; furthermore, every `sparse`
     check is used only to *exclude* spans (if a $\mathbb{Z}[i]$-linear
     dependence exists, its reduction mod $p$ exists as well; conversely,
     `pairs` verifies every surviving three-term span over $\mathbb{Z}$ via
     exact Cramer determinants `minor3`).
   - `findspan` (`core.hpp`) and `real::span` (`real.hpp`): $p = 65537$
     ($256^2 \equiv -1 \pmod{65537}$). Used strictly as a *necessary* condition
     for a five-term / four-term linear span (a random $16$-row projection
     modulo $65537$ can only introduce false positives, never miss a genuine
     $\mathbb{Z}[i]$-span; every surviving match is then verified over
     $\mathbb{Z}$ / $\mathbb{Q}$).
   - `ccz_cut.run_cut_exclusions`: $P_{\text{cut}} = 998244353 > 8^8$
     ($\sqrt{-1} = 3^{(p-1)/4} \bmod p$) and $P_{\text{joint}} = 2^{64} - 2^{32} + 1 > 14^{14}$
     ($\sqrt{-1} = 7^{(p-1)/4} \bmod p$). By Hadamard's inequality, any $k \times k$
     minor of a matrix with entries in $\{0, \pm 1, \pm i\}$ has norm at most
     $k^k$; since $P_{\text{cut}} > 8^8$ (matrices of width $8$) and
     $P_{\text{joint}} > 14^{14}$ (matrices of at most $14$ rows), a nonzero
     minor over $\mathbb{Z}[i]$ cannot vanish modulo $p$, so mod-$p$ rank equals
     exact rank over $\mathbb{C}$ (and in any case, `rank(E[1:]) < rank(E)` is
     a sufficient condition for non-membership over $\mathbb{C}$).
6. **Sieve completeness (`stage_ext sieve`).**
   `sieve_mod::Run::test` enforces `assert(!stopped)` (`maxmatches = 20000`
   never reached) and `assert(cnt == 0)` on every second-branch join, verified
   again in `cert_ccz_m3_rank8.py`.

---

## 7. Stage-to-file verification map

| Stage | Command / module | What is verified and asserted |
|---|---|---|
| 0 | `verify_challenge/cert_ccz_m3_rank8.py` | Exact symbolic equality of $16\sqrt{2}\,X^{\otimes 9}|\mathrm{CCZ}\rangle^{\otimes 3}$ with `stabrank_verify.target_vector("CCZ", 3)` at all $512$ entries; compiles the $4$ C++20 binaries with `-UNDEBUG` |
| 1 | `stage_cut` (`local_blocks`, `pairs`, `cats`) + `ccz_cut.py` | $1080$ 3-qubit rays, $30$ aligned rays, $15$ two-ray spans; $56$ CS + $28$ binary clauses; $44$ `CCC/CCO/COO` bounds covering $6696$ Paulis each; $1152$ lifts $\to$ $32928$ entangled / $39453$ total four-term $\mathrm{CCZ}^{\otimes 2}$ identities ($27556$ scaled terms); $424$ product-cut orbits & $15168$ joint line-cut rank tests $\to$ $0$ survivors |
| 2 | `ccz_classes.py` | Local expectation support ($28$, rank $6$), $\mathbb{F}_8$ trace FT, polar ranks; dynamic generation of all $30$ independent classes & $877$ joint orbits ($6{,}473{,}908{,}224$ independent outcomes); dependent-flip bounds (`XYY`, rigidity of $30$ pairs, parity planes) & all $26{,}387$ affine flats of $\mathbb{F}_2^6$ |
| 3 | `stage_joint` (`lower`, `lower28`, `proof_batch`), `ccz_orbits.py`, `stage_ext` (`check5`, `extension28`) | Rank $\ge 5$ on all $7$ key classes; `lower5.bits` ($72$) & `lower28.bits` ($26$); $24$ of $26$ classes excluded directly; unique 5-column spans in classes $5$ & $28$ excluded across all opposite branches ($0$ matches; $6{,}371{,}348$ checks per opposite branch for class $28$) |
| 4 | `stage_joint` (`odd_batch`, `residual`), `stage_real` (`stage_batch`, `lifts`), `ccz_orbits.py` | All $1649$ odd reps excluded in `{1,6,12,20}`; all $2069$ even 6-qubit orbits classified ($784$ empty, $776$ frames, $509$ undecided); all $4$ residual masks excluded; class $12$ has $0$ lifts; classes $1, 6, 20$ reduce to $24, 63, 3$ verified exact orbits ($307, 1456, 20$ solutions) |
| 5 | `ccz_final.py`, `stage_ext` (`densebranch`, `sparsebranch`, `sieve`) | Class $1$ dense orbit $14$ + $23$ sparse orbits + simultaneous exclusion of orbit $10$; class $20$ dense control; section sieve on all $83$ (class $6$) and $4$ (class $20$) feasible bases ($0$ survivors, `!stopped`); independent $276$-case cross-check across all $92$ orbits of `{1,5,6,20,28}` |

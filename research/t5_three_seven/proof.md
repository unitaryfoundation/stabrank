# Six stabilizers cannot span three cubic-phase ququints

Natsuki Yamaguchi (Copull) | https://copull.ai

Let $w$ be a primitive fifth root of unity, $f(a)=w^{a^3}/\sqrt5$ and $t=f^{\otimes 3}$. We show $\chi(t)\ge 7$ for unrestricted complex coefficients and arbitrary stabilizer entanglement. All labels, exponents and polynomial arguments below are in $\mathbb F_5$.

The proof has two steps. Pauli measurements constrain the pairs of columns that can have large overlap. The remaining small configurations are ruled out by a Gram inequality averaged over two embeddings. The [certificate](../../verify_challenge/cert_t5_three_seven.py) builds and runs [projections.c](projections.c) and checks the comparison matrices in Python. It needs a C99 compiler. Every table is rebuilt. In particular no census of optimal decompositions of two copies is needed.

## 1. Stabilizer conventions

For $n$ sites use the Weyl operators

$$
 D(x,z)|a\rangle=w^{z\cdot(a+x/2)}|a+x\rangle .
$$

A ray has a label space $L$ of dimension $n$, isotropic for the commutator form $(x,z),(x',z')\mapsto z\cdot x'-z'\cdot x$. Write $d(u)$ for its eigenvalue exponent at $u\in L$. This is linear because the product law has trivial phase on $L$. A signed check means a nonzero label and a specified exponent. We count proportional labels only once, scaling the exponent with the label.

The rank-one projector is $5^{-n}\sum_{u\in L}w^{-d(u)}D(u)$. Indeed this is the group average, of trace one. Trace orthogonality then gives squared overlap zero for two rays disagreeing anywhere on $L\cap M$, and $|L\cap M|/5^n$ otherwise.

Equivalently a ray has an unscaled representative equal to a quadratic phase on an affine space and zero elsewhere. To see this, diagonal labels fix the coset of the translation space of $L$, by maximal isotropy. Moving along a basis of translations gives a linear phase increment in the base point for each generator. The coefficients on the other basis directions are symmetric by commutation, so integrating gives a quadratic (use $1/2$ on the diagonal). Conversely, the differences of a quadratic give the translation checks, and the support equations give the diagonal checks.

An outcome of a Pauli measurement takes a ray to zero or a ray. If not deterministic, keep the $(n-1)$-dimensional kernel of commutation inside $L$ and adjoin the measured check. The new ray can be decoded onto $n-1$ sites by taking an affine section. For $x=0$ solve $z\cdot a=d$ for the first active coordinate. For $x\ne0$ take $a_j=0$ at the first active coordinate of $x$. This reads one point per translation orbit and determines the others by the eigenvalue equation. In either case it restricts a quadratic to an affine space. Coordinates on the section are the remaining digits. This also proves closure under contraction against a stabilizer bra, by resolving its commuting checks and decoding.

Assume $t$ is in the span of at most six rays. Take independent rays and pad to six with computational rays. We will use the same columns throughout, including any with zero coefficient.

## 2. A small list of possible shared checks

If two columns share a signed check, projecting to any different exponent removes both. The decoded target must then have rank at most four. The C functions **make_cut** and **apply** compute it up to a common scale. For a nondiagonal label they evaluate on the section

$$
 \sum_{h=0}^4 w^{h(z\cdot a-d)-h^2 z\cdot x/2} t(a-hx).
$$

For diagonal labels they just restrict. Common normalizations are dropped.

On each site the Clifford
$U_b|a\rangle=w^{(a+b)^3-a^3}|a+b\rangle$
fixes $f$. Conjugation changes $z$ to $z+6bx$ up to an overall phase. Thus we can set $z_j=0$ wherever $x_j\ne0$. At any remaining nonzero $z_j$, translation lets us shift the exponent arbitrarily while keeping the label. We can also permute sites and rescale a direction by taking a power. Choose one nonzero translation entry first and scale it to one, or a diagonal entry if there are no translations. Sort the entries, translations first, diagonal entries next, identities last. The loops **ordered** and **sectors** include every resulting representative, with repetitions allowed.

There are 60 representatives. If a diagonal entry remains, one exponent suffices because the exponent can be shifted. Otherwise we test two different exponents, 1 and 2, at least one of which removes the pair. One diagonal family is set aside. The 74 tested sectors yield the following conclusions, with the finite test justified in Section 3.

* Outside the two families below, **exclude_four** rules out four columns for each tested sector.
* For $X_1 Z_2^\lambda Z_3^\lambda$, $\lambda\ne0$, one has a unique four-ray span in each sector. This is the **unique_four** case. We will rule out a shared check even here.
* The family set aside is $Z_i Z_j$ on two different sites. These three directions are fixed by the local reductions up to phases and permutations.

For the middle case write $s=y+z$ for the sum on sites two and three. Fourier transform site one with coordinates $\sum_a w^{ba}f(a)$ and write $d=b+\lambda s$ for the measured coordinate. These are Clifford changes of basis (the Fourier matrix exchanges translations and phases, and the shear is linear). Up to scale the output at $d$ is

$$
 H(d-\lambda s) w^{y^3+z^3},
 \qquad H(r)=\sum_h w^{-h^3-rh}.
$$

Here $H(0)=0$ since cubing permutes the field. The other four values are nonzero by **unique_four**. Each bright line is a stabilizer ray, since

$$
 y^3+(s-y)^3=3sy^2-3s^2 y+s^3.
$$

For $d=0$ **unique_four** checks that the only four possible columns are precisely these disjoint lines. Translation on site two moves between sectors and takes each such line ray to the corresponding shifted one, so uniqueness holds for all $d$. Disjoint support forces rank exactly four.

If a pair shares this signed check, the other four columns must all survive at each of the four alternative $d$ and give these four rays. The nonzero slices of any one stabilizer as $d$ varies are Pauli translates of each other up to scale. Indeed, the affine support translates between slices and the translated difference of the phases is affine linear. A Pauli translation preserves the leading quadratic coefficient $3s$ on the line. Hence each surviving column would need a single fixed $s$ throughout. Four distinct levels cannot be common to the four sectors, since a different $s=d/\lambda$ is missing in each. This proves that **every shared signed check is a pair sum**.

## 3. Reproducible finite exclusion

### Why one prime suffices

Use $p=1000000021$ with $w\mapsto77565402$. **make_one** verifies primality and order five. This gives reduction from $\mathbb Z[w]$. A nonzero $k$-row minor of $k\le4$ unscaled stabilizer columns is nonzero modulo $p$. Each of its four complex embeddings has absolute value at most $k^{k/2}$ by the column norm bound, so the nonzero integer norm has magnitude at most $k^{2k}\le65536$. Reduction to zero would force divisibility by $p$. Vanishing augmented minors always stay zero. Thus a true independent cover remains an independent cover after reduction. This argument requires no reduction of unknown coefficients.

A projected entry of an unscaled stabilizer is a sum of at most five roots, whose nonzero norm has magnitude at most $5^4$. Its zero pattern is therefore exact too. Nonzero rays can be recognized by their normalized arrays, since distinct canonical rays differ in support or in a ratio of fifth roots. For arithmetic in C, each dot product accumulates at most five products of residues, and $5(p-1)^2<2^{63}$. The largest pairwise sum of reduced residues is below $2^{31}$.

### From one site to two

**make_one** gives the five points and 25 phases $w^{a y^2+b y}$. For all 4060 triples, **triple** verifies independence and builds two independent annihilators using distinct free coordinates. **single_site** separately excludes every pair for $f$ by elimination. In particular $\chi(f)\ge3$.

**make_two** builds all 25 points, $6\cdot5\cdot25$ affine-line rays, and $5^5$ full-plane phases (two squares, one cross term and two linear coefficients). The 3900 normalized arrays are sorted and checked distinct. For each of the 156 projective Weyl directions, **image_table** tabulates the five decoded images of every ray. Each is zero or one of the thirty one-site rays. Each two-site ray has six deterministic directions, as expected for a two-dimensional label space.

For a one-site vector **participation** unions the ray indices in all triples spanning its reduction. If its true rank is at most two this mask is full, since we can extend a cover by any extra ray to a triple. If the mask is not full, every representation using at most three terms must involve three distinct, nonzero rays in the mask. This is a necessary test, so any extra triples obtained by reduction only enlarge the search.

### From two sites to three

For the two-site target in a given sector, **graph** constructs all 780 one-site masks. Suppose four independent rays cover it, again allowing extension from a smaller basis. Each ray $A$ is killed at 24 outcomes, four for each deterministic direction. An empty mask at any of these rules it out (**possible**). For each surviving pair $A,B$, at every such outcome with a non-full mask, the image of $B$ must be nonzero and in that mask (**permits**). Impose this in both directions. A true quartet forms a complete subgraph, so each member must have at least three neighbors.

In the four mixed cases only four vertices remain. **unique_four** matches them to the four predicted line rays, verifies all entries in the planted identity including the missing line, and checks the nonzero Fourier sums. In all other tested cases **exclude_four** takes the two largest indices $A,B$ of a possible quartet, then projects each smaller common neighbor modulo the span of $A,B$ and the target. An early dependence or a zero residue would stop the certificate. For a true quartet the last two residues must coincide projectively, since the four columns and target are dependent. We sort the full normalized residue arrays and check every tied pair that is also an edge. Across 2107465 residues the 15375 such collisions all have dependent stabilizer columns, checked by **independent**. The norm bound excludes any loss of a true independent quartet. These are deterministic array comparisons.

## 4. A Gram bound averaged over embeddings

Take unscaled columns and target for a moment. They have entries in $\mathbb Q(w)$, so solving on independent rows puts the coefficients in this field too. Apply both $w\mapsto w$ and $w\mapsto w^2$ to the relation, then normalize the columns and target separately for each embedding. Denote the resulting relations by $S_e c_e=t_e$ and average over the two values of $e$. The transformation of labels and exponents is $(x,z,d)\mapsto(x,ez,ed)$, so intersection and agreement data are unchanged.

For each of the three pair sums at most three columns can have that direction, even with different signs. Otherwise choose a value $s$ outside the at most four exponents of four such columns. Projecting to it leaves at most two terms for the decoded target $g_s\otimes f$, where $g_s$ has the quadratic phase on the line from Section 2. Contracting against $g_s$ contradicts **single_site**.

Thus each direction supports at most one group of two or three columns with a common exponent. Two groups intersect in at most one vertex. Indeed, two shared independent labels would give all their linear combinations as shared checks and some of these are not pair sums. For the same reason a nonorthogonal pair has intersection dimension at most one. A matrix $R$ bounding absolute off-diagonal overlaps in both embeddings can therefore be chosen with zero diagonal and

$$
 R_{ij}=\begin{cases}
 200/1000 & \text{in a common group},\\
 90/1000 & \text{otherwise}.
 \end{cases}
$$

The first bound is $1/5$, the second bounds $1/\sqrt{125}$.

For a column $i$, let $b_i$ bound the root mean square of $|\langle S_{e,i},t_e\rangle|$. If the support size is $n$, let $n_a$ count occurrences of phase difference $a$ there. Averaging the squared magnitude over the two embeddings is equivalent to averaging over all four primitive roots by complex conjugation. Since the sum of the four roots raised to a nonzero power is $-1$, the mean square is

$$
 \frac{5\sum_a n_a^2-n^2}{4\cdot125\,n}.
$$

For points and lines $n/125\le1/25$ suffices. **fidelity** and **scores** take all 31 plane directions and all $5^5$ quadratic phases on each. Translating a plane changes the cubic by at most a quadratic, so offsets add no possibilities. For full support, translating each variable can remove its square coefficient independently since 3 is invertible. This leaves $5^6$ choices of linear and mixed terms. The maxima are $30/500$ on planes and $36/500$ on full support. The same formula with 125 replaced by 5 gives the single-site maximum $6/20$, including the points which score $1/5$.

For a column in a group at sum $s$, the target has squared mass $1/5$ there. Inside the sector project the column onto $g_s$ on the first decoded factor. The squared projection norm is 0, $1/5$ or 1, as this is a one-site Pauli measurement. The value is independent of the embedding and any residual ray on the last factor is a stabilizer. Call the column aligned for value 1. Its mean square score is bounded by $(1/5)(6/20)=6/100$, and in the other cases by $6/500$.

At most one vertex of a group is aligned. Two aligned columns would share the additional check translating the pair by $(1,-1)$ with the phase increment of $g_s$. In the original coordinates the two aligned columns have the very same two-site factor supported on that line, so the lifted check has the same exponent. A vertex in two groups cannot be aligned, since this extra translation fails to commute with a different pair sum. These estimates allow the following choices for $1000 b_i$.
* 269 outside the groups,
* 245 at an aligned vertex,
* 110 at any other vertex in a group.

## 5. The final inequality

Set $C_i=(\mathbb E_e |c_{e,i}|^2)^{1/2}$. The Gram bounds and Cauchy-Schwarz, first for pairs of coefficients and then for each target overlap, give

$$
 1=\mathbb E_e\|S_ec_e\|^2\ \ge\ C^T(I-R)C,\qquad
 1=\mathbb E_e\langle t_e,S_ec_e\rangle\ \le\ b^T C .
$$

Yet $I-R-bb^T$ is positive definite in every allowed case. **profiles** chooses three groups (including empty ones), permits intersections of size at most one and sorts the six membership masks. This gives 32 profiles, allowing redundant permutations. **high_choices** gives all allowed choices of aligned vertices. **gram_tests** checks the rational bounds and all 297 scaled integer matrices $10^6(I-R-bb^T)$. **positive** uses fraction-free elimination, verifying every division and positivity of every leading principal minor. The controls include a singular matrix which must be rejected.

It follows that $1\ge C^T(I-R)C>(b^T C)^2\ge1$ since $C\ne0$. This contradiction proves the bound.

The [Copull proof collection](https://github.com/copull-ai/proofs) is the intended home for a companion Lean 4.36.0 development, `MagicStateStabilizerRank.lean`. Its `pivot_trace` and `gram_exclusion` lemmas describe the square-completion argument for positive pivots. The finite computations and the proof here are independent of that development.

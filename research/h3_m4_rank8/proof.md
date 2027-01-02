# The exact stabilizer rank of the four-copy qutrit Hadamard state

Write $w=e^{2\pi i/3}$, $z=1+\sqrt3$, and $f=(z,1,1)^t$. This certificate proves
$$
\chi(f^{\otimes4})=8.
$$
The lower bound allows arbitrary complex coefficients and arbitrary four-site stabilizer rays. No lower bound on another cell is needed.

Run `python verify_challenge/cert_h3_m4_rank8.py` with the repository dependencies and a C++20 compiler supporting signed 128-bit integers. The script compares all 81 target entries with $f^{\otimes4}/(6+2\sqrt3)^2$, builds the checker in a temporary directory, and recomputes the finite parts of this proof. No stored tables or search records are inputs.

For the upper bound, let $d$ count the nonzero coordinates of a triple $x$. Interpolate $(1,z^2,z)$ on the three possible residues of $d$ using the characters $w^{jd}$, $0\le j<3$. These are quadratic phases since $d=\sum x_i^2$ modulo three. Add $(z^3-1)$ times the point at the origin. This gives $f^{\otimes3}$ with four stabilizer columns. Tensoring with $(1,1,1)^t+(z-1)(1,0,0)^t$ gives eight.

## A two-column target

Use unnormalized stabilizer representatives with entries in $\{0,1,w,w^2\}$. Their field $K=\mathbb Q(w)$ does not contain $\sqrt3$, since the only real elements of $K$ are rational. Write
$$
f^{\otimes4}=A+\sqrt3 B,\qquad V=\operatorname{span}_K\{A,B\}.
$$
The annihilating rows of a stabilizer span have a basis over $K$. Each annihilator of the target annihilates both $A$ and $B$. Conversely a span containing these two columns contains the target. Equivalently, scalar extension gives a complex two-plane spanned by the orthogonal tensor powers of $(1\pm\sqrt3,1,1)^t$.

Suppose a minimum expansion uses $k\le7$ columns. They are independent. In the corresponding expansion of $[A\ B]$ each column has a nonzero coefficient row in $K^2$, by minimality. Our two cases concern the intersections of the unsigned stabilizer groups of these columns.

## Coordinates and measurements

Weyl labels are $(a,b)\in\mathbb F_3^{2n}$. We use
$$
 W_{a,b}|x\rangle=w^{b\cdot(x+a/2)}|x+a\rangle.
$$
All labels, exponents and outcome indices use arithmetic modulo three. The commutator is given by the alternating form $b\cdot a'-a\cdot b'$. Weyl multiplication on commuting labels is addition. The unsigned group of a stabilizer ray is a Lagrangian $L$. Its eigenvalues $w^{s(p)}$ are given by a linear functional on $L$. We call $s(p)$ the sign. We identify $(p,s)$ and $(-p,-s)$.

Here is the enumeration in `rays.hpp`. Project $L$ onto the shift coordinates with image $U$ of dimension $e$. Its vertical kernel is $U^\perp$. In a basis of $U$, the remaining phase data define a symmetric matrix $M$ by commutation. Conversely any such pair gives a Lagrangian. Row-reduced bases of $U$, all $M$, coset representatives $o$ and linear forms $\ell$ give the rays
$$
 x=o+U t\quad\longmapsto\quad w^{t^t M t/2+\ell^t t}
$$
with zeros off the coset. Here $U$ also denotes the basis matrix. Substitution gives sign $b\cdot o-\ell^t v$ for the label $(Uv,b)\in L$. This describes all characters. The enumeration checks $\prod_{i=1}^n(3^i+1)$ groups with $3^n$ rays each. The two-, three- and four-site dictionaries have 360, 30,240 and 7,439,040 rays.

For a nonzero label $p=(a,b)$ use a Clifford change of coordinates with an outcome coordinate $s$ and $n-1$ remaining coordinates. If $a\ne0$, choose its first nonzero site $j$ and let $x_j=0$. The slice of an input $v$ is
$$
 v_s(x)=\sum_{t=0}^2 w^{-t(b\cdot x+t b\cdot a/2-s)}v(x+ta).
$$
This is a linear reindexing, a quadratic phase and a length-three Fourier transform with a common normalization omitted. If $a=0$, solve $b\cdot x=s$ for the first nonzero site of $b$. In both cases the slice retains eigenvalue $w^s$.

A ray containing $p$ has exactly one nonzero slice. A ray without $p$ has all three. This follows directly by projecting its affine support onto the outcome coordinate in the new coordinates. We call the former rays pure at $p$ and the latter full at $p$. For a full ray the three restrictions have parallel supports and the same quadratic part. Their signed characters in the common remaining basis vary affinely with $s$. In particular the three ray indices within that basis, read as trit vectors, sum to zero. With the scalar of one restriction fixed, the other two use only additional powers of $w$. These facts hold because the entire transformed ray has a single common scalar times a quadratic phase on an affine space.

For a commuting label $q$, replace it by $q-\lambda p$ to clear the distinguished shift coordinate, or the distinguished phase coordinate when $a=0$. Drop that site. On slice $s$ the new sign is the old sign minus $\lambda s$. These rules follow by substitution into the slice formula. `sectors.hpp` uses two independent reduced labels to identify a two-site ray. `Census::check_readouts` checks all 33,022,080 signed readouts of the three-site dictionary directly against the amplitude formula, including the zero outcomes.

## Symmetries used for coverage

The operations on one site $(a,b)\mapsto(-b,a)$, permutations of the four sites, and the simultaneous operation $(a,b)\mapsto(a+b,a-b)$ on all sites preserve $V$ and permute the dictionary. Each label map is symplectic and leaves its eigenvalue exponent unchanged before identifying opposite labels. To see the action on the target, the Weyl expectation in the normalized local state with parameter $1\pm\sqrt3$ is $(1\pm\sqrt3)/4$ on the four nonzero axis labels and $(1\mp\sqrt3)/4$ on the four remaining labels. The simultaneous operation exchanges the classes on every site and hence exchanges the two endpoint projectors. Weyl matrices form an operator basis, and symplectic reindexing gives a unitary action because it preserves their multiplication and adjoints.

We write I for the identity, A for a nonzero axis, and B for the other class. A representative uses $(1,0)$ and $(1,1)$, with $(0,1)$ for the single-site A. Local quarter turns can reach every member of either class. Simultaneous parity permits interchanging the two nonzero outcomes. `Sym::verify` checks orbit coverage of all 9,840 signed measurements by the sixteen cases used below. The same generators act directly on signed label lists for the second half of the proof.

## When two groups share a label

At such a label a sign different from both signs kills the two columns. At most five remain on three sites. First we need *all* irredundant lists of up to five rays covering each three-site target. Irredundant means that deleting any single member destroys containment. This includes longer irredundant lists even when a shorter solution exists.

### Arithmetic and the two-site test

Reduce modulo $p=2^{31}-1$ with $w\mapsto 5^{(p-1)/3}$. The program verifies primality and the cube-root equation. For a nonzero Eisenstein integer reducing to zero, its positive integer norm is divisible by $p$. Hadamard's inequality bounds the norm of a size-$h$ minor of ray columns by $h^h$. For containment of a single target column after the first measurement the minor size is at most six, with at most one column having entries of modulus at most $3\cdot28=84$. Thus $6^6\,84^2<p$ suffices. Independence, containment and irredundancy in the three-site lists are exact over the original field. The unique coefficients in an independent cover can be reduced using a nonvanishing pivot minor. Subsequent necessary tests can discard a branch only when its required identities fail over the finite field.

For every ray in a possible three-site list there are 13 labels, each with two outcomes that kill it. The other four positions must cover the resulting two-site target. Lists shorter than five may first be padded to five distinct rays with zero coefficients. Put $D$ equal to the column space of the two-site target over the finite field. When its dimension drops below two we impose no condition. Otherwise reduce the 360 rays modulo $D$. Rays in $D$ are kept separately. Group all nonzero images by projective point.

* If the rays in $D$ span it, or if adjoining any single point class gives rank three, allow every partner. This covers every solution with fewer than four positions.
* Otherwise four positions are necessary. Their images must span a plane in the vector quotient, hence a projective line. Every relevant line must have total rank at least four on adjoining the rays in $D$. The checker keeps all rays on such lines, including the rays in $D$ whenever any line qualifies.

`lines.hpp` uses a linear projection to three field coordinates and divides by the first. It verifies nonvanishing denominators and distinct images for the points of this finite set. Every true line remains collinear. For each point, slopes to later points are grouped exactly, including the vertical slope. At the earliest point of a true line its bucket contains that entire line. Additional collinearities can only enlarge the retained set. The test on the rank of the original columns includes the common rays in $D$ just once. The quick bound for a two-point bucket subtracts the dimension of this common span.

### Compatibility on three sites

Make a graph on the 30,240 rays. For each ray, intersect the restrictions from the 26 outcomes killing it. An impossible outcome rules out the ray. At a four-position outcome every other member must survive and project to a retained ray. Impose these restrictions in both directions. A padded list gives a five-clique, so deleting vertices of degree below four to exhaustion is valid.

`covers.hpp` enumerates independent cliques in the remaining graph. A branch is discarded when the rank after adjoining the target exceeds five or exceeds the size still attainable. Once the target lies in the span, test irredundancy and stop that branch. The first vertex is chosen in degree order with index as a tie breaker. Subsequent choices run through the intersection with later neighbors, so every irredundant cover is tested.

The census gives the following numbers. In each entry the pair counts four-ray and five-ray irredundant lists. There are no shorter lists. A nonzero sign represents either of the two nonzero outcomes.

| Measurement | Sign zero | Sign nonzero |
| --- | ---: | ---: |
| AIII | (4, 1872) | (4, 1872) |
| AAII | (0, 0) | (0, 52) |
| AAAI | (0, 22) | (0, 0) |
| AAAA | (1, 468) | (0, 0) |
| ABII | (0, 0) | (0, 0) |
| AABI | (0, 0) | (0, 0) |
| AAAB | (0, 12) | (0, 0) |
| AABB | (0, 0) | (0, 0) |

### Which lists must lift

Let $m_j$ count the pure terms at sign $j$ and $m=\sum m_j\ge2$. The budget at sign $j$ is $k-m+m_j$. Each term killed is missing in two outcomes. We use 6 as the lower bound for an empty table entry.

1. For AAII the bounds are $(6,5,5)$. Summing gives $2m\le5$, so $m=2$, $k=7$ and at least one sign is zero. Measure a missing nonzero sign. Its five survivors must be an independent irredundant cover. The other two pure counts are either 1 and 1 or 0 and 2, the latter with 2 at sign zero. The test below excludes these lifts first.
2. An equal *signed* check on two terms permits killing both in two distinct outcomes. After the preceding exclusion only a local label can have this property. This also rules out duplicate projected rays at any retained measurement. Indeed two terms giving the same ray after measurement have a common signed subspace of dimension at least two. To see this, reduce the commuting parts of their groups modulo the measured label. Both images are the same three-dimensional Lagrangian. For full terms the two lifts differ by a linear multiple of the measured label, hence agree on a kernel of dimension at least two. A pure term contains every lift. The eigenvalues on any common label agree since the two projected rays coincide and are nonzero. A two-dimensional isotropic space cannot consist solely of local labels. Either two independent labels have different sites and their sum is nonlocal, or they lie on the same site and fail to commute.
3. No dependent five-list is now needed. Such a list would contain an irredundant four-list. A fifth distinct ray in its span could replace a basis ray to give another four-list overlapping it in three positions. `check_structure` checks that no two such four-lists exist. An independent list of survivors cannot contain a redundant member either, since every surviving term still has a nonzero coefficient row.
4. For AAAI, AAAA and AAAB, both nonzero outcomes need at least six rays. At most one term is killed in each, forcing $m=2$ with opposite nonzero signs and $k=7$. Thus five full terms at sign zero must lift, even in the case where a four-list exists.
5. For a local label choose a sign $s$ with minimal $m_s$, breaking ties arbitrarily. At least two terms are killed. Write $h$ for the number of survivors and $i\le j$ for the other two pure counts. Then $h\in\{4,5\}$, $2\le i+j\le7-h$, and $m_s\le i\le1$. Try all choices including the position of the possible pure term in the retained list. Either other sector can have the smaller count. Equal counts require only one order, as does $s=0$ by local parity. These cases exhaust the table.

### Reconstructing the other two sectors

The linear system on each retained list uniquely fixes its coefficient rows $c_a\in K^2$. Its pure columns contribute nothing elsewhere. For each full column the second sector can use any of the 27 rays in its basis with any of three phases. Once that ray is chosen the third-sector ray is fixed by the trit sum rule above, with three possible phases.

Subtract the full contributions from the required two-column target in each sector. The residual must be covered by at most the corresponding pure count. We can work over the prime field. In the actual expansion the remaining columns confined to one fixed sector are independent, and so are their reductions by the minor bound. Once the full coefficients have been reduced, these sector equations remain solvable by elimination on a nonzero minor.

`lift.hpp` processes first the sector with at most one pure position. It picks a direction containing as many proportional coefficient rows as possible. Take a linear combination of the two target columns annihilating that direction. Vary only the terms still visible in this combination. The residual combination must be zero or a multiple of a stabilizer ray, and must vanish if no pure position is available. The checker first tests ratios of nonzero entries and then exact dictionary membership. A lookup table built during this run reuses results only for the same target combination, budget, basis indices and scalar coefficients. It enumerates the postponed terms and verifies the entire residual. Passing choices sharing all second-sector ray indices lead to the same third-sector test.

For the last sector the checker uses the following necessary conditions.

* With zero or one position it tests zero or a single ray times a row.
* With two positions and residual rank two, choose two coordinates separating the residual directions. For any stabilizer ray in this plane the projective pair at these coordinates is $(1,0)$, $(0,1)$ or $(1,w^e)$. Enumerate the five possibilities and require two distinct dictionary rays.
* If the budget exceeds the residual rank by one, the images modulo the residual space must all be proportional. Group nonzero images by their normalized coordinates, adjoining the rays in the residual space to each class. Require sufficient rank. Hash collisions here can only add candidates. Any case with more slack is allowed.

No lift passes. This completes the case of a shared unsigned label.

## When the groups are pairwise transverse

Two normalized rays with transverse groups have inner product of modulus $1/9$. Indeed the squared inner product is the trace of the product of their rank-one projectors. Expand the two projectors as signed Weyl sums divided by 81. Only the identity contributes.

The search in `peaks.hpp` chooses the terms of a hypothetical cover one at a time, in order of largest **current** squared projection onto the target space. After each choice, project the target and the remaining rays orthogonally away from all chosen columns, then renormalize the remaining rays. These projected columns stay independent. Write $h$ for the number chosen, $K=7-h$ for the remaining budget and $r$ for the current target dimension.

### The peak bound

A coherence bound $\mu$ on the moduli of pairwise inner products becomes at most
$$
 (\mu+\mu^2)/(1-\mu^2)=\mu/(1-\mu)
$$
after removing a normalized ray. Thus we can take $\mu=1/(9-h)$. For a cover by at most $K$ remaining columns there must be a ray with squared target projection at least
$$
 \tau(K,r,\mu)=\frac{r-\mu\sqrt{r(K-r)(K-1)}}K .
$$
For the proof one may add orthogonal unit vectors in extra dimensions to reach $K$ columns. On the span, the sum $S$ of the $K$ ray projectors satisfies
$\operatorname{tr}(S-I)=0$ and $\|S-I\|_F^2\le K(K-1)\mu^2$.
For the target projector $P$ apply Cauchy-Schwarz to $S-I$ and $P-rI/K$. This gives $\operatorname{tr}(PS)\ge K\tau$. The extra vectors have score zero, and all thresholds used are positive.

We also bound earlier scores of a possible future pivot. Let $u$ be the current pivot, $v$ a candidate, $a=\|Pu\|^2<1$, $b=\|Pv\|^2$, $c=\langle u,v\rangle$ and $e=\langle u,Pv\rangle$. The score of $v$ after removing $u$ is
$$
 b'=\frac{b-|c|^2+|c-e|^2/(1-a)}{1-|c|^2}
 \ \le\ \frac{(\sqrt b+\mu\sqrt a)^2}{(1-a)(1-\mu^2)} .
$$
The equality follows by subtracting the squared distance to the span of the target and $u$ from the squared norm after removing $u$, then dividing by that norm squared. The inequality uses $|e|\le\sqrt{ab}$. The bound increases in both $a$ and $b$. When $a=1$ the target dimension drops by one. The checker uses no backwards lower bound across such a step.

The scale for inequalities is $10^6$. `threshold` rounds the necessary peak down by comparing squares with nonnegative sides. At a previously chosen pivot the candidate's score cannot exceed the pivot's score, which we round up. `precursor` uses this upper bound in the last inequality. It returns zero or a lower threshold at which even the upper estimate is still strictly too small. This is safe because every smaller score also fails. All candidates at the rounded boundaries are retained.

### Computing scores without square roots

For chosen raw columns $X$ use the two Gram matrices
$$
 G=X^*X,\qquad R=288\,X^*(I-P_V)X.
$$
Both have entries in $\mathbb Z[w]$. In fact, for raw columns $x_i$, set $a_i=A^*x_i$ and $b_i=B^*x_i$. Expanding the projectors onto the two orthogonal endpoints gives
$$
 288\,x_i^*P_V x_j=
 7(\bar a_i a_j+3\bar b_i b_j)-12(\bar a_i b_j+\bar b_i a_j).
$$
Border $G$ and $R$ by a tested column. A ratio of new to old determinant is the squared norm after projection away from the previous columns, with the factor 288 in the second matrix. Thus the complement of the score is the determinant ratio for $R$ divided by 288 times the ratio for $G$. On a zero pivot of $R$, the selected column adds nothing to the span of the target and earlier columns. Skip this pivot in $R$ while still taking it in $G$. The computation verifies that such a drop before the final test occurs only at position four.

The implementation uses fraction-free elimination. If the preceding leading determinant is $d$ and the new pivot is $D$, the remaining entries are updated by
$$
 T'_{ij}=(D T_{ij}-T_{ih}T_{hj})/d .
$$
Here $h$ denotes the pivot index and $d$ starts at one. This is the bordered-minor identity, obtained by clearing denominators in the Schur complement. Every division is exact.

For the integer ranges, a bordered minor of order $j$ has modulus at most $M^j$ by the Gram determinant bound, with $M=81$ for $G$ or $M=81\cdot288=23328$ for $R$. This follows also for non-principal borders by Cauchy-Schwarz on exterior products. Each Eisenstein coefficient has magnitude at most $2/\sqrt3$ times the modulus. The products and sums before exact division at a step using minors of order at most $j$ have magnitude bounded by $8M^{2j}$. For $G$ up to $j=4$ and $R$ up to $j=2$ this fits signed 64 bits. For $R$ up to $j=4$ it fits signed 128 bits. The final determinants and ratios are used directly at the wider size. The coarse bound $10^6\cdot23328^5\cdot81^4$ covers the scaled cross-products in the score comparison. Integer products for finite-field multiplication use 64 bits before reduction. All hashing and generation of test projections use unsigned arithmetic.

### Final exclusion

At each stage enumerate rays transverse to every previous choice. Keep only those meeting the current peak threshold without exceeding any preceding selected peak at its own stage. Use the backwards bounds above to stop an individual test early. The first three stages identify equivalent ordered choices under the stated generators. The keys record every signed label. For the first choice this leaves seven orbits out of 1,360 rays.

The checker sees 65,296 ordered pairs and 178,560 ordered triples including symmetry images. The counts of visited prefixes of sizes one through five are 7, 77, 136, 61 and 40. Four of the fourth choices lower the target dimension. In particular the target cannot be contained in the first four terms, so a cover must reach the fifth test.

For each remaining prefix it suffices to find a commuting measurement eliminating three of its terms with a residual budget of four. For three of the chosen rays take respective labels $p,q,p+a q$ with $p$ and $q$ commuting and $a=1$ or 2. Try outcomes $s,t$ different from the first two signs and with $s+a t$ different from the third. The labels $p,q$ are independent by transversality. Slice first at $(p,s)$ and then at the reduced label for $q$ with the corresponding corrected sign. The result is a two-site target, and every other term gives at most one two-site ray. `Separate::excludes` and `lines.hpp` find a target admitting no four-ray cover for **each** of the 40 prefixes. This is a search for a witness of impossibility for each prefix. No assumption is made that every triple has such a witness.

Both cases have now excluded $k\le7$. Together with the construction this gives $\chi(H_3^{\otimes4})=8$.

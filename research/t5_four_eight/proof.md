# Four cubic-phase ququints need at least eight stabilizers

Natsuki Yamaguchi (Copull) | https://copull.ai

Let $w$ be a primitive fifth root of unity, $f(a)=w^{a^3}/\sqrt5$ and $t=f^{\otimes4}$. We prove $\chi(t)\ge8$. A local calculation on two successive measurement outcomes prevents three columns from sharing a signed check. This gives an exact phase relation on paths of length two in the graph of large overlaps. We use that relation to prove a spectral bound strong enough for an averaged fidelity argument.

The [script](../../verify_challenge/cert_t5_four_eight.py) compiles [filters.c](filters.c) with a C99 compiler, runs the finite checks and proves the comparison inequalities by integer arithmetic. The argument does not require the rank or a classification of optimal decompositions of any smaller power.

## 1. Conventions and reductions

Over $\mathbb F_5$ let

$$
 D(x,z)|a\rangle=w^{z\cdot(a+x/2)}|a+x\rangle .
$$

For an $n$-site stabilizer its label space $L$ is $n$-dimensional and isotropic for $z\cdot x'-z'\cdot x$. The exponent $d(u)$ of the eigenvalue at $u\in L$ is linear since the product law has trivial phase there. A signed check specifies a nonzero label and its exponent.

The projector is the group average $5^{-n}\sum_{u\in L}w^{-d(u)}D(u)$, of trace one. Trace orthogonality gives zero squared overlap for two rays disagreeing anywhere on $L\cap M$ and $5^{\dim(L\cap M)-n}$ otherwise. A subgroup of checks likewise averages to the projector onto its common eigenspace.

An unscaled ray has a quadratic phase on an affine support. Indeed the diagonal checks cut out a coset of the translation space of $L$, by maximal isotropy. Moving along a basis of translations gives affine linear phase increments. Their coefficient matrix is symmetric by commutation, so integrating gives a quadratic using $1/2$ on the diagonal. Conversely these increments and the support equations give all the required checks.

Projecting to an eigenspace gives zero or a stabilizer. For a nondeterministic measurement keep the $(n-1)$-dimensional commuting subspace of the old checks and add the measured check. Decode on an affine section by solving $z\cdot a=d$ for the first active digit when $x=0$, or setting the first active digit of $x$ in $a$ to zero when $x\ne0$. In the latter case this reads one point per translation orbit, determining the others by the eigenvalue equation. The restriction preserves affine supports and quadratic phases. **make_cut** and **apply** implement this operation. For $x\ne0$ the unscaled formula on the section is

$$
 \sum_{h=0}^4 w^{h(z\cdot a-d)-h^2 z\cdot x/2} v(a-hx).
$$

Suppose seven or fewer rays span $t$. Select a basis and pad to seven independent rays with computational rays. Zero coefficients cause no difficulty.

## 2. No three columns share a signed check

If a triple shared a signed check, projecting to any other exponent would remove all three. Every further stabilizer projection and decoding would leave a target of rank at most four.

On each site the Clifford $|a\rangle\mapsto w^{(a+b)^3-a^3}|a+b\rangle$ fixes $f$. It changes $z$ to $z+6bx$ up to an overall phase in the Weyl operator. Eliminate $z_j$ wherever $x_j\ne0$. Any remaining nonzero $z_j$ allows arbitrary shifts of the eigenvalue exponent by translation. Permute the sites and scale the direction by a nonzero scalar, putting a translation digit equal to one first if possible, otherwise a diagonal digit equal to one. Sort the other nonzero translation digits, then the nonzero diagonal digits, then identities. The loops **ordered** and **sectors** include every resulting direction, with duplicates allowed.

There are 200 representatives. When $z\ne0$, one exponent suffices by the shift symmetry. Otherwise use exponents 1 and 2, at least one of which removes the triple. After this first decoding **verify_outcome** takes one more outcome. The second label and exponent are $(86,58,0)$ in little-endian base five, except that $(0,1,1)$ is used when the first label is $(0,106)$. These are choices of witnesses, with no completeness requirement on the second measurements. Each of the 235 resulting two-site vectors has rank at least five, as follows.

### Exact reduction

**make_one** verifies that $p=1000000021$ is prime and that $77565402$ has order five. We reduce $\mathbb Z[w]$ by sending $w$ to this element. A nonzero $k$-row minor of $k\le4$ unscaled stabilizer columns stays nonzero. Its four complex embeddings have magnitudes at most $k^{k/2}$ by the column norm bound. Its nonzero integer norm has magnitude at most $k^{2k}\le65536$, whereas reduction to zero would force divisibility by $p$. Vanishing augmented minors stay zero. This preserves every true independent cover without reducing unknown coefficients. An entry of a one-step projection of a stabilizer is a sum of at most five roots, with nonzero norm bounded by $5^4$, so projected zero patterns are also exact. Distinct canonical rays differ in support or in a ratio of fifth roots. Every dot product in the modular code accumulates at most five products and $5(p-1)^2<2^{63}$.

### Eliminating a quartet

The five points and 25 phases $w^{a y^2+b y}$ are the one-site rays. **triple** verifies independence of each of the 4060 triples and builds two independent annihilators with distinct free coordinates. **participation** unions the indices in every triple spanning a given reduced vector. If the true vector has rank at most two this mask is full because a cover can be extended with any extra ray to a triple. Thus for a non-full mask any representation using at most three terms uses three distinct nonzero rays in the mask.

**make_two** generates all 25 points, $6\cdot5\cdot25$ affine-line rays and $5^5$ full-plane phases, checking that the 3900 normalized arrays are distinct. **image_table** tabulates the five decoded images under all 156 projective Weyl directions. Each image is zero or one of the thirty one-site rays. Each two-site ray has six deterministic directions, as its label space has dimension two.

For a proposed four-column span, again pad to an independent quartet if necessary. Each member $A$ is killed at 24 outcomes, four for each deterministic direction. **graph** builds all 780 one-site masks for the target. An empty mask at any outcome killing $A$ rules it out (**possible**). For each pair $A,B$, at every such outcome with a non-full mask, the image of $B$ must be nonzero and in that mask (**permits**). Impose this in both directions. The true quartet must be a clique, so its members have at least three neighbors.

The largest remaining pool has size 104. **cliques** tries descending indices and **reject** tests all 210 surviving cliques across all sectors. Each has dependent columns or a target independent of them modulo $p$. The norm argument proves the exclusion over the complex numbers. **control** constructs a four-point span and verifies that all its vertices and directed edges survive and the target reduces to zero against the columns. This completes the proof that no triple shares a signed check.

## 3. Averaging the target overlap

For unscaled columns and target the relation has coefficients in $\mathbb Q(w)$ by solving on independent rows. Apply $w\mapsto w^e$ for $e=1,2$ and then normalize separately, obtaining $S_e c_e=t_e$. Checks transform by $(x,z,d)\mapsto(x,ez,ed)$, preserving the intersection and agreement structure.

We claim that for every column $i$,

$$
 \mathbb E_e |\langle S_{e,i},t_e\rangle|^2\le 1/25.
$$

On a support of size $n$ let $n_a$ count the phase differences equal to $a$. By conjugation the two-embedding average equals the average over the four primitive roots. The latter is

$$
 \frac{5\sum_a n_a^2-n^2}{4\cdot625\,n}.
$$

Indeed, a nonzero difference contributes a sum of $-1$ over the four roots. For $n\le25$ the support bound $n/625$ suffices. **numerator** checks the remaining cases using the following exact reductions.

* For $n=125$, solve a support equation for one digit and ignore the affine offset, which changes the phase by at most a quadratic. After permutation we have $x^3+y^3+z^3+(a x+b y+c z)^3$ with $a\le b\le c$ in the digit order. Translation in coordinate $j$ adds, up to the factor 3 and lower terms, the quadratic $x_j^2+u_j(u\cdot x)^2$ for $u=(a,b,c)$. **pivots** finds independent pivot coefficients in the six-dimensional space of quadratics. Translation can set these coefficients to zero, since translations change existing quadratic terms only in lower degrees. **plane** ranges over every remaining quadratic and linear coefficient. The largest numerator is 8750.
* For $n=625$ the four squares are removed independently by translations. **full** sorts the linear coefficients by permutation, and takes all $5^6$ mixed terms for each sorted tuple. The largest numerator is 58750.

Both maxima are at most $100n$ as required.

## 4. A spectral estimate using paths of length two

Fix either embedding and put $G=S^\dagger S$. We prove

$$
 G-\frac{7}{25} I\ \text{is positive definite}.
$$

Call a nonorthogonal pair an edge of type $r$ if the two label spaces intersect in dimension $r$. Its magnitude is $5^{(r-4)/2}$. Here $0\le r\le3$ because the rays are distinct. At any vertex the two shared subspaces belonging to two incident edges intersect trivially by Section 2. Their dimensions therefore sum to at most four.

If the incident dimensions at $B$ sum to four along $A,B,C$, the two subspaces span the full label space of $B$. Let $P,Q$ be their signed check projectors. Then $PQ=|B\rangle\langle B|$, $\langle A|P=\langle A|$ and $Q|C\rangle=|C\rangle$. In particular the **phase as well as the magnitude** satisfies

$$
 G_{AC}=G_{AB}G_{BC}.
$$

### Isolated pairs of type three

Type-three edges are disjoint, and their endpoints have no type-two edges. Use each as a single block with metric

$$
 M=\begin{pmatrix}a&\rho\\\bar\rho&a\end{pmatrix},
 \qquad a=18/25,\qquad |\rho|^2=1/5 .
$$

It is positive definite with smallest eigenvalue at least $272/1000$. Measure its two coefficients $v$ by the scalar $\sqrt{v^\dagger Mv}$.

For a third vertex let $z$ be its overlap column against the pair. If both entries have magnitude at most $1/25$, then $z^\dagger M^{-1}z\le 2/(625\cdot(272/1000))$. Otherwise, reversing the pair if necessary, the first is of type one. The path identity gives $z=(s,\bar\rho s)^T$ with $|s|^2=1/125$. Thus

$$
 z^\dagger M^{-1}z=\frac{a(1+1/5)-2/5}{125(a^2-1/5)} .
$$

Both estimates are at most $(110/1000)^2$. By Cauchy-Schwarz in the block metric we may use $110/1000$ for every block-to-single interaction. For two blocks this gives $110/1000$ times the sum of absolute coefficients of the second, relative to the first block norm. Passing to the second block norm multiplies by at most $\sqrt{2/(272/1000)}$, giving a bound $300/1000$. **constants** checks the cleared inequalities.

### Remaining vertices

Make a graph on the singles using just edges of type two. For any length-two path the endpoints have overlap $1/25$ in magnitude by the path identity. The graph is therefore triangle-free. Let $A$ be the Hermitian matrix of the type-two entries, with zeros elsewhere. For each graph we may subtract the positive semidefinite matrix

$$
 (h/100)(I+A)^2
$$

on the singles for any chosen integer $0\le h\le50$. Take a real lower comparison on absolute coefficients and block norms. The diagonal on a single of degree $d$ becomes $a-(h/100)(1+d/25)$. For the magnitudes to subtract off the diagonal use

* $(1-2h/100)/5$ at an edge, since it has no common neighbor,
* $|1-kh/100|/25$ when there are $k\ge1$ common neighbors, since every path contributes exactly the original complex entry,
* $90/1000$ for all other pairs of singles, bounding $1/\sqrt{125}$.

The diagonal on a block is one. Use the block bounds above for all remaining interactions. This gives **comparison** after scaling by 10000.

The generator **graphs** fills upper triangular rows in order. It considers every subset of later neighbors that introduces no triangle and permits nonincreasing final degrees. Pruning a later vertex whose current degree already exceeds the current final degree is safe. Every graph has such an ordering. With zero, one, two or three blocks the counts are 2202, 44, 3 and 1. For each graph **gram_tests** finds an $h$ for which **positive** verifies all leading principal minors by fraction-free elimination, checking every division. A singular control is rejected. This proves the claimed spectral estimate.

## 5. Conclusion

In each embedding $1=\|S_e c_e\|^2>(7/25)\|c_e\|^2$. Yet by Cauchy-Schwarz on the seven entries and two embeddings,

$$
 1=\mathbb E_e\langle t_e,S_e c_e\rangle
 \ \le\ \sqrt{\mathbb E_e\|S_e^\dagger t_e\|^2\ \mathbb E_e\|c_e\|^2}
 \ <\ \sqrt{(7/25)(25/7)}=1 .
$$

This contradiction rules out the seven-column span.

The companion Lean 4.36.0 development `MagicStateStabilizerRank.lean` is intended for the [Copull proof collection](https://github.com/copull-ai/proofs). It includes `pivot_trace` and `gram_exclusion` for positive pivots. The spectral estimates, graph enumeration and finite tests here require no external proof files.

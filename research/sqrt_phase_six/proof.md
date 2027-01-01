# Eight stabilizers are necessary for six square-root phases

Natsuki Yamaguchi (Copull) | https://copull.ai

Let $\zeta=\exp(i\pi/8)$, $f=(1,\zeta)^T$ and $t=f^{\otimes6}$. We prove $\chi(t)\ge8$, meeting [Fedor Kuyanov's upper bound](../../bounds/qubit_sqrtT-m6-upper-8.json). We allow arbitrary complex coefficients and arbitrary entanglement.

The key is to follow just **two** Pauli measurements. The first discards a proposed term of a seven-term span. The second discards a term of the resulting six-term span. At four qubits we can exclude five columns by the Galois argument of the [earlier census](../../verify_challenge/cert_sqrtt_galois_census.py), even for a target obtained by both measurements. We then count checks at weights three and four using purity. This last step avoids a search over six-qubit rays.

The [certificate](../../verify_challenge/cert_sqrt_phase_six.py) needs Python and a C99 compiler. The [finite calculation](sections.c) generates all its dictionaries and uses only integers. No stored search data or previous lower bound is needed.

## 1. Four simultaneous targets

Scale every stabilizer to have nonzero entries in $\{1,i,-1,-i\}$. The span of these columns is defined over $\mathbb Q(i)$. Since $\zeta$ has degree four over this field, it contains $t$ precisely when it contains all four vectors

$$
 v_j(a)={\bf1}_{|a|\equiv j\bmod4}\,i^{\lfloor |a|/4\rfloor},
 \qquad j=0,1,2,3.
$$

Indeed, test $t=\sum_j\zeta^j v_j$ against linear equations for the span over $\mathbb Q(i)$ and equate coefficients. The degree follows from irreducibility of $X^8+1$ over the rationals (shift by one and use the prime 2) and $i=\zeta^4$. **target** constructs these vectors. Applying the same Gaussian-linear measurement to all four respects their common span.

Use Hermitian Paulis $P(x,z)=i^{|x\mathbin{\&}z|} X^x Z^z$. A signed check has a nonzero binary label and an eigenvalue $(-1)^d$. A pure stabilizer on $n$ qubits has an $n$-dimensional isotropic space of labels for $z\cdot x'+z'\cdot x$, with consistent signs. Conversely, specifying signs on an independent commuting basis fixes a ray. This follows by averaging the signed group to get a projector of trace one. Pauli projection takes a stabilizer to zero or a stabilizer. If the outcome is not deterministic, keep the $(n-1)$-dimensional commuting subspace of the old checks and adjoin the measured one.

**project** takes outcome bit $e$. For $x=0$ solve $z\cdot a=e$ for the first active digit. Otherwise on the section with the first active digit of $x$ set to zero it reads

$$
 v(a)+(-1)^{e+z\cdot(a\oplus x)}i^{|x\mathbin{\&}z|}v(a\oplus x).
$$

These are the projected entries up to an irrelevant common factor. In the translation case they determine the omitted entries by the eigenvalue equation. In either case the remaining digits are ordinary affine coordinates. Restriction to this section preserves stabilizers up to scale or zero, by their affine-support and quadratic-phase description below.

## 2. A necessary test at four qubits

A stabilizer support is a coset of the translation space of its labels, since the diagonal checks are precisely its annihilator. On coordinates $u$ of a translation basis the phase exponent modulo four is

$$
 \sum_j a_j u_j + 2\sum_{j<k} b_{jk}u_j u_k ,
 \qquad a_j\in\mathbb Z/4,\quad b_{jk}\in\mathbb F_2
$$

up to a constant. To see this, build each point by adding the selected basis translations in order. Each step adds a constant and twice a linear function of the earlier choices. Conversely these phase differences give the translation checks. A binary affine change of coordinates preserves the form, since XOR of bits modulo four is their sum minus twice the pairwise products.

**spaces** lists every binary subspace in reduced row form by choosing the pivot set and each allowable nonpivot entry to the right of a pivot. **dictionary** chooses one support representative with zero pivot digits and takes all the displayed parameters. **distinct** checks all 36720 normalized arrays are distinct by sorting full codes.

Reduce Gaussian integers modulo $p=65521$ by $i\mapsto24297$. **initialize** checks primality, the square root of $-1$ and every inverse. A nonzero $5$-row minor of five stabilizer columns stays nonzero. Its integer norm is at most $5^5=3125$ by the column norm bound and would be divisible by $p$ if it vanished on reduction. Any smaller cover can be padded to five independent columns by adding computational basis rays. Vanishing augmented minors stay zero, so a true five-column span of all four target vectors remains a five-column span after reduction. This uses no reduction of unknown coefficients.

Let $V$ be the span of the four reduced target columns. **possible** returns true without further tests when $\dim V<4$. This deliberately relaxes the test. Otherwise five independent columns containing $V$ have residues of rank one modulo $V$. Evaluate three linear forms annihilating $V$ and group nonzero images by their projective point in the three-dimensional output space. Zero images belong to every group. A necessary condition is a group whose union with the zero images has rank at least five in the original sixteen coordinates. The case of five independent zero images is included.

**annihilators** starts with powers of 17, 67 and 117 and adjusts the four pivot coefficients, verifying the three forms vanish on a basis of $V$. This need not separate all quotient classes. A collision can only retain extra candidates. **projective_key** uses the first nonzero component to normalize. The table compares full keys, resolving address collisions by linear probing. **rank_five** uses all sixteen coordinates and **insert** performs field elimination. Products plus one residue are bounded by $65521\cdot65520<2^{32}$. Table sums use at most sixteen reduced residues. Only the table address uses intentional unsigned wraparound. It never replaces a key comparison.

## 3. From five qubits back to six

Suppose seven columns span $t$. If any column has the check $(-1)^{1-e}P$, take outcome $e$ and decode. The other six must span the four projected vectors. Again we may extend to six independent stabilizer columns in the five-qubit space.

For each signed check of any of these six, the opposite outcome leaves at most five columns. Thus the four twice-projected vectors must pass Section 2. **allowed** returns the mask of signs passing this necessary test at a label. Results are evaluated as needed. A single failure suffices to discard a column.

**groups** enumerates every possible unsigned label space on five qubits. For a translation subspace $W$ given by **spaces**, the diagonal labels are $W^\perp$. Subtract them from each translation lift to make its diagonal part vanish outside the pivot positions. Its remaining coefficients form a symmetric binary matrix by commutation, with the diagonal unrestricted. Every such matrix works. This enumeration gives 75735 spaces and 32 sign choices per space.

**signs** intersects bit masks on the 32 sign choices. On products, **product** accounts for the extra sign. For commuting $(x,z),(x',z')$ its exponent modulo two is half of

$$
 |x\mathbin{\&}z|+|x'\mathbin{\&}z'|+2|z\mathbin{\&}x'|
 -|(x\oplus x')\mathbin{\&}(z\oplus z')|
$$

modulo four. The remaining sign bit is the parity of the chosen generator signs. This tests each signed ray until rejected or all 31 checks have passed.

Only the following first outcomes are needed.

* At weight three, test both outcomes for every word.
* At weight four, test both outcomes for mixed nonidentity letters. For four equal nonidentity letters test outcome bit zero, excluding a column with the negative check.

Site permutations preserve $t$. The global phase gate $S^{\otimes6}$ preserves the four-dimensional span, multiplying $v_j$ by $i^j$. It sends $X,Y,Z$ to $Y,-X,Z$. Complex conjugation followed by $X^{\otimes6}$ preserves the target ray and sends $X,Y,Z$ to $X,Y,-Z$. Both transformations preserve stabilizers. Thus one may reduce by these actions. **orbit** and **sectors** verify coverage of all 3465 required signed checks by the 18 cases of **screen**. For every case **survivors** finds at most two admissible signed five-qubit rays. Six independent rays are impossible.

As positive controls, **control** requires acceptance for four unmeasured copies and tests a first computational outcome leaving five copies. The six fifth powers of the one-qubit stabilizers span the symmetric five-qubit space by the Vandermonde determinant on the five finite ratios and the point at infinity. Every signed check on all six of these product rays must survive.

## 4. Purity forces equal rows

For each original column let $A_j$ count its unsigned labels of weight $j$. We have shown $A_3=0$, and every weight-four check is positive with all four nonidentity letters equal.

There are at most 15 weight-two words. A pair supporting two distinct ones must differ on both sites by commutation, so it supports exactly three and no other weight-two support can meet it in one site. If there are $k$ such disjoint pairs, then $A_2\le3k+\binom{6-2k}{2}\le15$.

The purity on a set $B$ of sites is $2^{-|B|}$ times the number of labels supported inside $B$, by partial trace of the stabilizer projector and Pauli orthogonality. Complementary purities agree since the state is pure. Summing over the two-site sets and their complements gives

$$
 4(15+5A_1+A_2)=15+10A_1+6A_2+3A_3+A_4 .
$$

Hence $A_4=45+10A_1-2A_2\ge15$.

Draw an edge between the two sites **omitted** by each weight-four word. Color it by the common letter. Distinct incident edges must have the same color. Otherwise the corresponding checks overlap on three sites with unequal letters, violating commutation. A component on at least three vertices therefore has a single color and at most one edge on each pair. A component on two vertices has at most three edges. **purity** checks the preceding integer bounds and all disconnected component sizes, whose total capacity is at most ten. Thus the graph is connected, monochromatic and complete.

It follows that each column has equal entries at binary indices 1 and 31, with the least significant digit first. For color $X$ or $Y$ the positive word on mask 30 takes index 1 to 31 with unit phase. For color $Z$ the positive words on masks 15 and 39 force entries 1 and 31 to vanish respectively. The two intersections have odd weights one and three. **separating_rows** checks these statements. The target entries are $\zeta$ and $\zeta^5$, which differ. This contradicts the span assumption and proves the sharp lower bound.

The companion Lean 4.36.0 development `MagicStateStabilizerRank.lean` is intended for the [Copull proof collection](https://github.com/copull-ai/proofs). It includes `purity_floor`, `sheet_gap` and `six_copy_screen` for the last implication, with the survivor condition explicit. The finite calculation and the proof here require no external proof files.

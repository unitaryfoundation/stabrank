# The stabilizer rank of the four-copy qutrit T state

Let $w=\exp(2\pi i/3)$, $\xi=\exp(2\pi i/9)$ and $T=(1,\xi,\xi^2)^t$. This certificate proves
$$
\chi(T^{\otimes 4})=9.
$$
It treats arbitrary complex coefficients and arbitrary stabilizer rays, including entangled ones. To reproduce the finite checks run `python verify_challenge/cert_t3_m4_rank9.py` from the repository root with its dependencies and a C++20 compiler. The script checks all 81 target entries and builds all finite sets from scratch.

## Three columns

Use $K=\mathbb Q(w)$. The degrees of $\mathbb Q(\xi)$ and $K$ over the rationals are six and two. Thus $1,\xi,\xi^2$ are a basis of the former field over the latter. At a trit string $x$ let $m(x)$ be its ordinary digit sum. Define the columns $Y_j$ by
$$
 Y_j(x)=[m(x)\equiv j\pmod 3]\ w^{\lfloor m(x)/3\rfloor},\qquad j=0,1,2.
$$
Then $T^{\otimes 4}=Y_0+\xi Y_1+\xi^2Y_2$. We call $j$ the grade. All stabilizer rays have representatives over $K$. Their span has annihilating rows defined over $K$, so containing the tensor power is equivalent to containing all three columns. Write $V$ for their span.

On just two sites, each grade restricts to an affine line, and its three phase exponents interpolate by a quadratic over $\mathbb F_3$. Thus each two-site column is a stabilizer. Taking two copies of this three-term construction gives nine terms.

Assume a minimum expansion uses $k\le 8$ stabilizer rays. Its representatives are independent and every coefficient row in the corresponding expansion of $[Y_0\ Y_1\ Y_2]$ is nonzero. We will first eliminate all common signed Weyl labels of two representatives, with one exception for the grade measurement. A trace inequality then gives a contradiction.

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
with zeros off the coset. Here $U$ also denotes the basis matrix. Substitution gives sign $b\cdot o-\ell^t v$ for the label $(Uv,b)\in L$. This describes all characters. The enumeration checks $\prod_{i=1}^n(3^i+1)$ groups with $3^n$ rays each. The two- and three-site dictionaries have 360 and 30,240 rays.

For a nonzero label $p=(a,b)$ use a Clifford change of coordinates with an outcome coordinate $s$ and $n-1$ remaining coordinates. If $a\ne0$, choose its first nonzero site $j$ and let $x_j=0$. The slice of an input $v$ is
$$
 v_s(x)=\sum_{t=0}^2 w^{-t(b\cdot x+t b\cdot a/2-s)}v(x+ta).
$$
This is a linear reindexing, a quadratic phase and a length-three Fourier transform with a common normalization omitted. If $a=0$, solve $b\cdot x=s$ for the first nonzero site of $b$. In both cases the slice retains eigenvalue $w^s$.

A ray containing $p$ has exactly one nonzero slice. A ray without $p$ has all three. This follows directly by projecting its affine support onto the outcome coordinate in the new coordinates. We call the former rays pure at $p$ and the latter full at $p$. For a full ray the three restrictions have parallel supports and the same quadratic part. Their signed characters in the common remaining basis vary affinely with $s$. In particular the three ray indices within that basis, read as trit vectors, sum to zero. With the scalar of one restriction fixed, the other two use only additional powers of $w$. These facts hold because the entire transformed ray has a single common scalar times a quadratic phase on an affine space.

For a commuting label $q$, replace it by $q-\lambda p$ to clear the distinguished shift coordinate, or the distinguished phase coordinate when $a=0$. Drop that site. On slice $s$ the new sign is the old sign minus $\lambda s$. These rules follow by substitution into the slice formula. `sectors.hpp` uses two independent reduced labels to identify a two-site ray. `Census::check_readouts` checks all 33,022,080 signed readouts of the three-site dictionary directly against the amplitude formula, including the zero outcomes.

## Signed labels and symmetry

Coordinate permutations preserve $V$. At any one site use
$$
 U|x\rangle=w^{-[x=2]}|x+1\rangle.
$$
This carries $T$ to $\xi^{-1}T$ and permutes the grades. Its phase exponent is quadratic over $\mathbb F_3$. Direct substitution takes a signed label $(a,b,s)$ at that site to $(a,b+2a,s+b)$. The simultaneous multiplication by $w^{\sum x_i}$ on all sites preserves the three columns up to scalar and changes $s$ by $-\sum a_i$. We use these transformations on the whole presumed expansion.

After local powers of $U$, a nonzero shift may be taken to have zero phase label. Write A and B for shifts $1,2$, C and D for pure phase labels $1,2$, and I for the identity. Sort sites and identify opposite labels. The sign can still be translated arbitrarily if a pure phase label occurs or the shift sum is nonzero. Otherwise keep all signs. In `rays.hpp`, `Sym::verify` checks coverage of the 9,840 nonzero signed directions by these generators. There are 41 orbits. A repeated signed label means that **two terms have the same eigenvalue** on that label.

We handle CCII, CCDD and CCCC separately. We write $Z_i$ for the unit phase label on site $i$ and use $\eta=\sum_i Z_i$ for the grade label.

## Exact finite tests

The ring $\mathbb Z[w]$ maps to the field of order $p=2^{31}-1$ by sending $w$ to $5^{(p-1)/3}$. The checker tests primality by trial division and checks the primitive cube root relation. A nonzero Eisenstein integer reducing to zero has squared modulus at least $p$, since its integer norm is divisible by $p$.

For up to six raw stabilizer columns, a nonzero minor of order $k$ has squared modulus at most $k^k$ by Hadamard's inequality. It stays nonzero. To test containment of an individual projected target column, adjoining it increases the relevant order to at most seven. Its entries have modulus at most three after one measurement of the four-site target. Thus $7^7\cdot9<p$ suffices for these mixed minors. In particular the three-site irredundant lists and their coefficient solves are exact. More generally, if any selected raw stabilizer columns span required data over $K$, an independent sublist still has full rank after reduction, so the data must lie in its reduced span. This implication also applies to the two-site and paired dictionaries below. A reduced target of unexpectedly small rank is allowed conservatively in the five-position tests.

The operations in `field.hpp` use 32-bit unsigned field representatives, with products widened to 64 bits. Both $a+b$ and $a+p-b$ are below $2^{32}$. Folding a product at bit 31 before subtracting $p$ gives the same bound. The unsigned mixing operations choose projection coefficients or table slots. Keys are compared exactly.

## A five-position test

Let $D$ be a three-dimensional target over the prime field. We need a necessary test for covering it by at most five dictionary rays. For now the dictionary may have either 360 or 10,440 entries.

Group the nonzero images modulo $D$ by projective point. Keep the rays in $D$ separately. Let their span be $B$.

* If $B=D$, or if adjoining all rays at some single point to $B$ gives rank four, allow all candidates. This includes every possible cover by four or fewer rays. Indeed such a cover has image of dimension at most one modulo $D$.
* Otherwise a successful cover needs five rays. Its quotient images span at most a vector plane, or a projective line. Every such line on which the original columns together with $B$ reach rank at least five is allowed. Keep all rays in those groups and in $D$. If no line passes, five rays are impossible.

To implement this, linearly map the quotient into three field coordinates and divide by the first. Verify nonzero denominators and distinct images for the points of the finite set. Every true line stays collinear. Additional collinearities can only enlarge the retained set. At each point group the later points by slope, including a separate value for vertical. At the earliest point of any line the entire line is included. The rank calculation uses the original columns. When adding ranks of individual groups as a quick upper bound, count $B$ only once. The implementations are `lines.hpp` and `twins.hpp`. A target of rank below three in this test gives no restrictions.

## A repeated sign on an ordinary label

Take one of the ordinary representatives in `reps`, with repeated sign $s$. Both other outcomes give three-site targets needing at most six terms. We compute all irredundant lists at these two outcomes, stopping as soon as one is impossible.

### The compatibility graph

Each three-site stabilizer ray has 13 projective labels and two outcomes per label that kill it. If that ray occurs, the other five positions must cover each resulting two-site target. Pad shorter lists to six distinct rays with zero coefficients for this test. For each of the 1,092 signed measurements, apply the five-position test to the two-site dictionary. If five are necessary, every other position has to survive and project to a retained ray. If five are impossible, no ray killed by that outcome can occur.

Build a graph on the 30,240 rays by imposing these restrictions in both directions. Padded lists are cliques of size six, so delete vertices of degree below five until stable. The implementation in `covers.hpp` checks that the three-site target has rank three and no remaining ray lies in its span.

### Enumerating the lists

Let $m\le6$ be the length of an inclusion-minimal list. Its columns are independent. In the quotient by the three-dimensional target their rank is $m-3$. The code maps that quotient linearly to four field coordinates and divides by the first, which it checks is nonzero for every remaining ray. The resulting affine points lie in a space of dimension at most $m-4$. In particular $m\ge4$.

Order vertices by degree, breaking ties by index. For a first vertex $i$ take only later neighbors. If the selected points all coincide, search the coincident group for $m=4,5,6$. Otherwise take the earliest selected $j$ with different image. Keep the common neighbors with image equal to that of $i$, and the noncoincident common neighbors later than $j$.

* On the line $ij$, check lengths five and six.
* For length six, group off-line points by the plane they span with that line. In coordinates, subtract the image of $i$, take the quotient by the direction to $j$ and group by slope. Check each group together with the on-line points.

Thus a collapse of dimension cannot hide a valid list. Within each pool a depth-first search checks independence, adjacency and containment on the original reduced columns. Discard a branch if adjoining the target needs more dimensions than the budget or the number of columns still attainable. Stop after containment and test minimality by deleting each column in turn. At a fixed length the preliminary pool rank check only rejects when the pool has too little rank, or when the pool itself has exactly the required size and fails containment.

### Requiring the same physical terms

All surviving minimal lists have length six. For a pair of outcomes that both admit lists, every one of the six remaining physical terms must be full. Indeed a pure term would leave at most five in one of the two outcomes. We must have $k=8$ and exactly two pure terms, both at $s$.

The two systems now fix the six coefficient rows uniquely. Match the lists by a permutation preserving the unsigned basis and the coefficient row up to multiplication by a cube root of unity. Only one match survives. Here are the numbers of lists for the cases with two nonempty outcomes, in the chosen coordinates.

* AAII, AACC and AADD have 216 lists each at signs 0 and 1.
* AAAA has 2,664 lists at each of 0 and 1.
* AABB has 826 lists at each of 1 and 2.
* ABII has one list at each of 1 and 2, giving the single match.

For this match, `match.hpp` computes the six rays at $s$ by the trit sum rule. Enumerate the $3^6=729$ choices of their relative phases and subtract their contributions. In every case the residual three-column matrix has rank three in the prime field. It cannot be supplied by the two pure terms. This excludes every ordinary repeated sign.

## Two exceptional phase labels

Take $q=Z_1+Z_2$ or $q=Z_1-Z_2-Z_3+Z_4$. By symmetry the repeated sign is zero. Retain the two sectors $q=1,2$ together. They are called the two sides. There are at most six surviving terms. A term can be a single ray on just one side or two rays from the same three-site basis, with relative phase $w^k$. Each term still has a nonzero coefficient row. The positions in the two sides are associated by the same physical term.

### A second measurement

For a three-site label $p$ choose signs $s,t$ on the two sides. Lift $p$ to the commuting label $\tilde p$ with first phase coordinate zero. Its first shift coordinate is determined by commutation with $q$. Taking these signs on the two sides is equivalent to measuring
$$
 \tilde p+cq \quad\text{at sign }h,\qquad
 s=h-c,\quad t=h-2c.
$$
This has a solution for every sign pair. To see the formula directly, use the value of $q$ as the first computational coordinate, leaving the other three coordinates unchanged. If the reduced label has a shift, the Fourier slice at fixed first coordinate has the added phase from $cq$, replacing $h$ by the required sign. In the diagonal case solve the constraint with that same sign. The result is a common Clifford slice, followed by retention of the two first-coordinate values. In particular every other physical term gives either zero, a single two-site ray on one side, or two rays in the same two-site basis with a relative cube root of unity.

There are $2\cdot360+360\cdot9\cdot3=10,440$ dictionary entries for this last test. If the five-position test fails, no surviving term can be killed on both sides by this second measurement. For any proposed term, run through its common basis labels $p$. At a present end it is killed if the chosen sign differs from its eigenvalue exponent, and an absent end is always zero. This condition includes all choices of $s,t$ that kill the term.

For efficiency `Canonical` in `twins.hpp` groups the $364\cdot9=3,276$ measurements under coordinate permutations preserving the line of $q$, the simultaneous phase operation, and products of powers $U^{d_i}$ with $q\cdot d=0$, identifying $q$ with its phase vector. These fix the omitted sector and may exchange the two retained sectors. They preserve the physical target span and the two measurements up to the stated label action. Impossibility for a representative therefore excludes the transformed physical cases as well. This gives 82 and 33 orbits, respectively. The tests exclude 2,202 and 2,124 signed measurements.

### Cells and pairs

Classify the remaining terms by their ends before choosing the relative phase. The first case has 5,010 choices including singletons, the second has 276. The checker verifies a support restriction for every one. Each end lies entirely in one of three cells of nine entries on its side. These cells are the level sets of $Z_3+Z_4$ for the first case and $Z_2+Z_3$ for the second, with original site numbers. On each cell the target has exactly one nonzero column. Its ray occurs among the possible ends. Say that an end is exact there if it is proportional to that target. No two-sided term has two exact ends.

We need to rule out exactly two terms at a cell. Two possibilities require testing.

1. Both ends are exact.
2. Two distinct nonexact ends span the target there. These possibilities really occur in the local dictionary.

All other cases fail by nonzero coefficient rows or lack of containment. In particular, if just one end is exact and the other is independent of it, the latter's row would have to vanish. The enumeration in `Sparse` tests the rank of each triple of rays and includes 18 and 36 genuine unordered pairs, respectively, summed over the six cells.

For each pair, including two copies of the exact end, inspect all possible opposite ends, including absence. The following test always succeeds. There is a three-site label with **nonzero shift** on which the two ends in the given cell have the same sign. If both opposite ends are present, they also have equal signs to one another on that label.

This implies a common signed physical label. For two full terms choose $c,h$ from the two common signs as above. The operator with label $\tilde p+cq$ has sign $h$ on both retained ends of each term. The signs along the three sectors of a full term are affine, so the third sign also agrees. A term confined to one side imposes just the one sign equation, and the same construction applies. The shift is nonzero, contradicting the already established ordinary case. This excludes every cell of incidence two.

### Four forced terms

At most six terms reach either side, with at most one end each. Every cell must receive something. Since incidence two is impossible, at least two cells on each side receive just one term. Select two such cells on each side. Each requires an exact end and no term is exact at both ends, so they give four distinct terms.

For each choice of the two remaining cells, `Cut` in `paired.hpp` enumerates those four terms. Each selected cell has 28 choices, counting the one-sided term and the relative phases for the possible ends on the opposite remaining cell. The coefficient row of each term is fixed by its selected cell. The computation divides the first target entry there by the corresponding nonzero term entry and uses the resulting scalar in the grade column of that cell.

Subtract these contributions on the two remaining cells. There are only two terms left, both confined to these cells after retention. For any choice involving a two-sided selected term the residual has rank three or two. In the rank-two case all remaining dictionary entries in its plane together have rank below two. This rules out the choice. The test uses $9(28^4-1)=5,531,895$ choices per exceptional label.

Thus the four selected terms are confined to single sides. The remaining two cells now have at most two terms available, so each must also have just one, with an exact end. Again a term cannot be exact at both ends. This requires six terms all confined to signs 1 or 2 of $q$. The omitted sign 0 needs at least three terms, because its three grade columns have disjoint nonempty supports. This contradicts $k\le8$ and excludes both exceptional labels.

## The remaining signed intersections

Let $\eta$ be the grade label $Z_1+Z_2+Z_3+Z_4$, where the sum denotes addition of Weyl labels. We have excluded all signed intersections away from its line. Normalize the physical columns to unit length. For two stabilizer rays with Lagrangians $L,M$, the squared overlap is zero if their signs disagree anywhere on $L\cap M$. Otherwise it is $3^{\dim(L\cap M)-4}$. Indeed each rank-one projector is the sum of the signed Weyl operators divided by 81. In the trace of the product only opposite labels contribute, leaving a character sum over the intersection.

Let $P_j$ be the projector onto grade $j$. Write $f$ for the number of full columns at $\eta$, $m_j$ for the number pure at $j$, and $h_j=f+m_j$. Form $X_j$ from the $h_j$ nonzero projections at grade $j$, each normalized. A full column $x$ gives $\sqrt3 P_j x$ in $X_j$. Each grade requires at least three terms. Indeed `lower` in `match.hpp` reduces the 30,240 three-site rays modulo the one-dimensional target in that grade. It verifies that every image is nonzero and the projective images are distinct. A cover by one or two rays would violate one of these checks.

Let $E_j$ be the sum of the squares of the moduli of the off-diagonal entries of $X_j^*X_j$, counting ordered pairs. We claim
$$
 \sum_j E_j\ \le\ \frac{1}{27}\sum_j h_j(h_j-1).
$$

* Two columns pure in the same grade either have intersection of dimension one or have a sign disagreement somewhere. Their squared overlap is at most $1/27$.
* A pure and a full column have squared overlap at most $1/81$, since a nontrivial intersection would force a sign disagreement. Normalizing the full projection in the pure column's grade multiplies that squared overlap by three.
* For two full columns $x,y$, the intersection has dimension at most one. A larger intersection would have a nontrivial kernel for the difference of the two sign functionals, giving a forbidden common signed label. If the intersection is trivial then each of the three numbers $|\langle x,W_\eta^a y\rangle|^2$ equals $1/81$. Otherwise the two signs disagree on a generator of the intersection, and the change in the second sign is linear in $a$. Hence at most one of the three numbers is nonzero, and that one is $1/27$. The three-term Fourier identity gives
$$
 \sum_j|3\langle x,P_j y\rangle|^2
   =3\sum_{a=0}^2 |\langle x,W_\eta^a y\rangle|^2\le 1/9.
$$
This accounts for all three appearances of this ordered pair.

Call a grade solved if its target column belongs to the span of the columns pure at that grade. Let $b$ count these grades. Each consumes at least three pure columns. If two grades were solved, the third would have at most two terms available. Hence $b\le1$.

Restrict the three-column coefficient matrix of the expansion to the $f$ full rows. The kernel consists exactly of the coordinate span of the solved grades. Indeed a combination in the kernel uses only pure columns, and projecting to its respective grades proves the assertion in one direction. Uniqueness of coefficients gives the reverse implication. Thus the remaining $3-b$ columns of this restricted matrix are independent. In grade $j$, each unsolved grade different from $j$ gives a zero combination of the projected columns. These relations are independent by their restrictions to the full positions. Column normalization preserves the nullity. Consequently the nullity of $X_j$ is at least $l_j=3-b$ in a solved grade and $l_j=2-b$ otherwise.

Cauchy-Schwarz on the nonzero eigenvalues of the Gram matrix yields
$$
 h_j+E_j\ge \frac{h_j^2}{h_j-l_j},
 \qquad E_j\ge \frac{h_j l_j}{h_j-l_j}.
$$
The last expression decreases with $h_j$. For $b=0$, all $h_j\le8$ and the sum of these lower bounds is at least $8$, exceeding $56/9$. For $b=1$ the solved grade has $h_j\le8$ and the other two have $h_j\le5$. The sum is at least $8/3+2\cdot5/4$, exceeding $(56+2\cdot20)/27$. Both cases contradict the upper estimate. This proves the claimed rank of nine.

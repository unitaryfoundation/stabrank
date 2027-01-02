# Nine stabilizers for seven and eight copies of the qubit face state

**Theorem.** For the state $f$ of the challenge orbit `qubit_T`,
$$
\chi(f^{\otimes 7})=\chi(f^{\otimes 8})=9.
$$
Here $\chi$ is the minimum number of stabilizer rays spanning the state
over $\mathbb C$. The coefficients are arbitrary and each stabilizer may
entangle all the sites.

The main point is a rank defect. Seven copies and their antipodes span a
plane that survives every nonzero sequence of commuting even Pauli
projections. A proposed list of $k$ stabilizers, doubled by spin reversal,
therefore has rank at most $2k-2$. A trace estimate forces two columns to
have a common signed even check. Its opposite outcome leaves six terms.
The same estimate applies again, now leaving at most four. To reverse
these projections we keep the coefficients of the terms. In the last
case the six terms would have to join four Bell outcomes in all six
possible pairs. Here three colors suffice to see the contradiction.
Moving a term between two different types of outcomes would have to
preserve its color and cycle it at the same time.

Run `python verify_challenge/cert_qubit_t7_rank9.py` from the repository
root with the challenge dependencies and a C++20 compiler. The script
checks the target and a short upper bound, builds `verify.cpp` in a
temporary directory, and recomputes all the finite sets below. It uses
one thread and reads no saved search results. The same run certifies
both lower bounds.

The five-copy parity argument follows Xo1otl's
`verify_challenge/cert_qubit_face5_exact.py`. The Bell contraction
uses the argument of Jonas Helsen in `research/h7_h9_bell/proof.md`
as adapted to the face state in `research/product_bell_moments/proof.md`.
The use of commuting measurements and weighted lists draws on Dev D.
Goyal's `research/cat_m10_rank9/proof.md`. We give all the arguments
needed here and recompute the base case within this certificate.

## The ray and a matching upper bound

We can drop any common nonzero scalar. Write
$$
 f=(1,z)^t,\qquad z=(1+i)(\sqrt3-1)/2,\qquad z^2=i-(1+i)z.
$$
The Bloch vector is $(1,1,1)/\sqrt3$. In particular the Clifford $SH$
(Hadamard followed by the phase gate) fixes the ray and cycles $X,Z,Y$
with positive signs. We can use this cycle independently at each site.
The Python function `check_state` compares $z$ with the ratio of the two
entries of `orbit_state("qubit_T")`.

For clarity, we include a three-term identity for the four-copy
upper bound of Labib and Russo recorded in
`bounds/qubit_T-m4-upper-3.json`. For bits $x,y,u,v$, use the
following unnormalized stabilizer columns.
$$
\begin{aligned}
 R&=[x=u]\,i^x(-1)^{yv},\\
 S&=i^{y+v}(-1)^{xu+yv},\\
 T&=[y=v]\,i^{x+y+u}(-1)^{xu}.
\end{aligned}
$$
Reducing modulo the quadratic equation for $z$ gives
$$
 z^{x+y+u+v}=(z-z^2)R-i z^2 S+(z^2-i z)T.
$$
`check_state` verifies all sixteen entries symbolically. Tensoring the
identity with itself gives nine terms for eight sites. Contracting the
last site with $\langle0|$ takes any decomposition on eight sites
to one of no greater length on seven. It remains to rule out eight
terms on seven sites.

## Pauli calculus

On $n$ qubits write $d=2^n$. A signed Hermitian Pauli acts by
$$
 P|j\rangle=(-1)^s i^{|x\land z'|}(-1)^{z'\cdot j}|j\oplus x\rangle.
$$
Here $x,z'$ are binary masks, the dot product is binary and $|\cdot|$
counts set bits. In `algebra.hpp` this has label $x+d z'+d^2s$. The
local digits $0,1,2,3$ mean $I,X,Z,Y$. The support size of the word is
its weight. The commutator sign of two words is determined by
$x_1\cdot z'_2+x_2\cdot z'_1$. The product of commuting signed words
includes the phase in this display, as computed by `product`. We write
$-p$ for the opposite sign. A check of a vector fixes it with eigenvalue
$+1$. Measuring outcome $p$ means applying $\Pi_p=(I+p)/2$.
Nonidentity always refers to the unsigned word, also when working
modulo previously fixed checks.

A stabilizer ray is a common eigenspace of $n$ independent commuting
Pauli words. Its unsigned checks form a maximal isotropic binary space
of dimension $n$. A Clifford is a unitary that conjugates Paulis to
Paulis. An independent commuting list of $r$ signed
generators fixes a code of dimension $2^{n-r}$, since its projector is
the average of its $2^r$ products and only the identity has nonzero trace.
A change of Clifford coordinates sends such a list to fixed bits. For
example, rotate the first generator to a product of $Z$ letters, compute
its parity in one bit by controlled additions, and negate that bit if
needed. The remaining generators commute with this bit's $Z$ and can be
cleared there by multiplication. Iterate on the other bits. Subsequent
checks are read in the commutant modulo the signed group already fixed.
The number of *logical bits* is the number of unfixed bits.

The diagonal checks impose an affine support. The shifts of the other
checks act transitively there, since the rank of the shift projection is
$n$ minus the dimension of the diagonal subgroup. Reading the amplitude
ratios along a shift basis gives
$$
  i^{\ell\cdot v}(-1)^{\sum_{j<k} Q_{jk}v_jv_k}
$$
in affine coordinates $v$, up to a common scalar. The linear exponent
uses integer bits modulo four. Conversely uniform superposition on free
bits, phase gates, controlled signs and an affine embedding realize each
such column. We choose a representative with first nonzero entry one.

A stabilizer under Pauli projection is zero or a stabilizer up to scale.
Indeed, unless an eigenvalue is already fixed, a check anticommuting with
the measurement can be replaced by the measured generator, after clearing
the other anticommuting generators against it. A stabilizer bra is a
Clifford change followed by fixed-bit selections, so contraction cannot
increase rank. Removing fixed bits preserves rank since we can reattach
them. The following consequences will be used repeatedly.

* **Minimum lists.** A shortest list is independent and all its
  coefficients are nonzero. Every target check $S$ fixes every column of
  a shortest list. The wrong sign would lose a column under $\Pi_S$.
  If a column has a check $R$ anticommuting with $S$, the map
  $\Pi_S\Pi_{-R}$ kills the column and halves the target. Otherwise $S$
  commutes with the whole maximal isotropic group and has a definite sign.
* **Slices.** In Clifford coordinates, the nonempty slices of a stabilizer
  on some measured bits have affine index set. Any two differ by a Pauli
  on the remaining bits and a fourth root of unity, including their
  relative scalar. A stabilizer generator product translating between
  the two occupied indices gives this assertion. In particular the
  unsigned groups on the remaining bits are equal.
* **Common lifts.** Suppose $l$ surviving columns have $h$ independent
  signed checks in common after one measurement $p$. At least $h-l+1$
  lift in common before it, independently of $p$. Use the section acting
  by the same Pauli on both halves. Each projected check lifts to the
  section or its product with $p$, by the commuting subgroup description
  of measurement. A column already fixed by $p$ allows both choices.
  Choose the lifts on generators and extend by multiplication. Agreement
  costs at most $l-1$ linear conditions over the binary field, comparing
  the choice for each column to the first one. When $p$ and the checks
  are even, these lifts are even.
* **Splitting a ray.** Two nonzero terms summing to a nonzero stabilizer
  term on $n$ logical bits share at least $n-2$ independent signed checks.
  Project opposite a check of the sum. If both images always vanish,
  both columns are the sum ray. Otherwise some such projection gives
  nonzero proportional images. Their $n-1$ checks lift with loss at most
  one. Every common check fixes the sum as well.

A check called *shared* below is present on at least two columns and is
nonidentity modulo the checks already fixed.

## The spin plane and the trace inequality

Use seven physical qubits. Put $\Theta=Y^{\otimes7}K$, where $K$ is
complex conjugation in the computational basis. This antiunitary squares
to $-I$. In particular $v$ and $\Theta v$ are orthogonal. Conjugation
by $\Theta$ multiplies a Hermitian Pauli of weight $w$ by $(-1)^w$.
The parity of weight is additive on commuting Paulis, as is also seen
by counting the sites with different nonidentity letters. Thus an even
measurement preserves the spin action on the selected code.

The conjugation $\sigma$ of $\mathbb Q(i,\sqrt3)$ over $\mathbb Q(i)$
takes $z$ to $-1/\bar z$. It sends the unnormalized product to a scalar
multiple of its spin reverse. This remains true after any of our
commuting even projections, since their matrices are Gaussian rational
and they commute with $\Theta$. Suppose the resulting vector $v$ is
nonzero. Any complex span of stabilizer columns containing $v$ also
contains $\sigma v$. Indeed, take independent columns and solve on a
nonsingular minor using the Gaussian representatives above. The
coefficients lie in $\mathbb Q(i,\sqrt3)$, so we may apply $\sigma$.
In particular $v$ needs at least two columns. An odd check of $v$ would
fix $\sigma v$ but negate $\Theta v$, which is impossible.

For a stabilizer $s$ in this code, its even checks have codimension one
in its full group. If all checks were even, they would fix the
orthogonal ray $\Theta s$ as well. With $n$ logical bits there are
therefore $n-1$ independent even checks modulo the fixed ones. They
define precisely the plane spanned by $s,\Theta s$. Write $P_s$ for its
rank-two projector. The two orthogonal unit vectors can be regarded as
one quaternionic line. Only complex matrices are needed below.

Suppose $k$ stabilizers $s_j$ span $v$, and write $B=\sum_j P_{s_j}$.
The span of the $s_j$ and its spin reverse intersect in at least the
plane of $v$. Hence $\operatorname{rank} B\le 2k-2$. Applying
Cauchy-Schwarz to the nonzero eigenvalues gives
$$
  2k+2\sum_{j<l}\operatorname{Tr}(P_{s_j}P_{s_l})
   =\operatorname{Tr} B^2\ \ge\ \frac{(2k)^2}{2k-2}.
$$
Let $c_{jl}$ be the size of the common signed even group, including
identity, in the code. Put $b_{jl}=c_{jl}$ if the signs agree everywhere
on the common unsigned even group and $b_{jl}=0$ otherwise. Expanding
the two projectors as Pauli averages gives
$\operatorname{Tr}(P_{s_j}P_{s_l})=2^{2-n} b_{jl}$. In the second case
the relative sign character sums to zero. Consequently
$$
 \boxed{\quad\sum_{j<l} b_{jl}\ \ge\
                2^{n-2}\frac{k}{k-1}.\quad} \tag{1}
$$
In the absence of shared checks the sum is at most $\binom{k}{2}$.
With $n=7$ and $2\le k\le8$ the excess required over this bound is at
least nine. For $(n,k)=(6,6)$ the sum must be at least 20, and for
$(5,4)$ it must be at least 11. Both require at least five incidences of
shared nonidentity checks, counting a check once per pair carrying it.
The bound also forces sharing at $n=5$ for $k=2,3$.
`check_counts` checks the integer roundings.

## Exact finite calculations

### A field that preserves the necessary ranks

On any number of sites we work with the two coordinate columns $A,B$
of $A+Bz$ over $\mathbb Q(i)$. We obtain these from $z^{|x|}$ by the
recurrence in `z_power`. A covering list of Gaussian representatives must
span both columns over $\mathbb Q(i)$ by solving on an independent
minor and equating coefficients. This applies also to projected targets.

Use the prime $P=998244353$ and map $i$ to $3^{(P-1)/4}$.
`algebra.hpp` checks primality by trial division and checks the square
of this image. A nonzero $k$-row minor of $k$ independent representatives
with entries in $\{0,1,-1,i,-i\}$ has positive integral squared modulus
at most $k^k$ by Hadamard. For $k\le8$ this is less than $P$. Vanishing
of the reduced determinant would imply divisibility of that integer
by $P$, so the minor remains invertible. Cramer's rule therefore also
preserves the two coefficient equations, with denominators invertible
modulo $P$. A measured column can always be put back into the same unit
gauge. Only the necessary direction, from an actual cover to a field
cover, is used for exclusion.

Field residues are in $[0,P)$. Sums and differences fit signed 32 bits,
and products use signed 64 bits before reduction. In `algebra.hpp`
`Basis` eliminates pivot coordinates in insertion order. Where
coefficients are required, `solve` in `catalog.hpp` checks the
reconstruction at every coordinate on both right hand sides. Indexing
by a hash never replaces comparison of full vectors.

For a single measurement, `slice` removes a parity bit for a diagonal
Pauli. Otherwise it evaluates $(I+p)v$ at the point with a chosen
shift pivot bit zero in each pair $\{j,j\oplus x\}$. This is a Clifford
chart up to scale. More generally, `coordinates` first imposes the
diagonal checks of the code, then chooses a complement to the shift
space in the resulting affine support. The entries on this section
determine the vector by the signed translation equations. Restricting
a stabilizer in the code to these coordinates gives a nonzero stabilizer
by affine substitution. Equivalently, one can use translations along
the shift basis to restore the missing bits by controlled Paulis.

### Small dictionaries and their covers

`build_dictionary` takes every reduced row echelon basis of a binary
support space, filling exactly the nonpivot positions to the right of
each pivot. Translate by a vector zero on the pivots. On the resulting
coordinates take all four linear coefficients per variable and both
quadratic coefficients per unordered pair in the phase formula above.
Normalization and a distinctness check give 1,080 rays on three bits
and 36,720 on four.

Consider a target plane of dimension two in the field. For a cover by
$k$ independent rays the images modulo the plane span dimension $k-2$.

* For at most three terms, all nonzero images are proportional.
  `Fibres` groups them by normalized image. `possible_three` first checks
  the rank of the zero fibre, then the joint rank of that fibre and each
  nonzero class. Rank two in the former or rank three in the latter
  suffices for retention. It also retains a target whose plane has
  dropped dimension. For $f^{\otimes3}$ the zero fibre is empty. The
  nonzero fibres of size at least three consist of 72 independent
  triples of size three, checked in `triples`. In particular two terms
  are impossible, and the four-copy identity gives an upper bound
  of three by contraction.
* For four terms on four bits, `Vocabulary` first excludes three terms.
  If a column has check $t$, the outcome $-t$ needs at most three
  terms. Test this on every signed nonidentity Pauli, including odd
  ones, and keep just the rays passing on all their checks.
* `quartets` checks that none of the retained rays is in the plane.
  Choose the least index of a proposed cover as anchor and quotient by
  its image as well. The other three images now span a line. Test all
  triples of later indices from each projective fibre **together with
  the entire zero fibre**. Keep independent fours. With only zero
  images after this quotient, four independent rays would be impossible.

Denote by $E_h$ the unnormalized four-copy vector restricted to parity
$h\in\{0,1\}$. In its three free bits the entries are
$$
 E_h(x_2,x_3,x_4)=z^{x_1+x_2+x_3+x_4},\qquad
 x_1=h\oplus x_2\oplus x_3\oplus x_4 .
$$
Put $V_h=E_h\otimes f$.
`Parities` obtains the following census for $V_h$.

| $h$ | Permitted signed checks | Retained rays | Independent fours |
|---|---:|---:|---:|
| 0 | 304 | 234 | 24 |
| 1 | 434 | 4,068 | 1,089 |

In particular both $V_h$ require at least four terms. We use these same
lists twice, first at five copies and then on Bell outcomes at seven.

## Five copies need six terms

We include the base calculation. Let $A_j$ count weight-$j$ checks of
a five-qubit stabilizer, with $A_0=1$. The purity on a set of $s$ sites
is $2^{-s}$ times the number of checks supported there, by partial trace
of the Pauli projector. Sum equality with complementary purity over all
singletons and then all pairs to get
$$
\begin{aligned}
 8(5+A_1)&=5+4A_1+3A_2+2A_3+A_4,\\
 2(10+4A_1+A_2)&=10+6A_1+3A_2+A_3 .
\end{aligned}
$$
Thus $A_2+A_4=15$. If no pair supports two weight-two checks,
$A_2\le10$. Otherwise two different checks on one pair must differ at
both sites to commute, preventing any weight-two check from connecting
that pair to a third site. At most three can lie on any pair, so
$A_2\le3+3\binom32=12$. This proves $A_4>0$.

Pick a column of a shortest decomposition of length at most five.
By site permutations and local cycles, a weight-four check becomes
signed $ZZZZI$. On its opposite parity outcome $h$ at most four terms
survive. They must give one of the independent fours just tabulated for
$V_h$. The remaining term is confined to the other half. In the same
decoded coordinates on both halves, each visible term has 65 possible
other slices. There are 16 distinct Pauli translates up to phase (the
stabilizer has size 16 among 256 labels), four phases, and zero.

In `five.hpp`, `Lift::search` writes $c_j$ for the coefficient pairs of
the four known columns. Let $r_j$ denote a choice of their other slices
in the same unit gauge, with any relative phase included. The residual
$$
 L(y)=V_{1-h}(y)-\sum_{j=1}^4 r_j(y)c_j
$$
must vanish or be one column times a fixed pair. For fixed $r_1,r_2$,
$\det(L(y),c_4)$ is independent of $r_4$. Its nonzero entries must
all have the same fourth power, since their ratios are fourth roots of
unity. This tests each $r_3$ before pairing it with any $r_4$. Likewise
$\det(L(y),c_3)$ tests $r_4$. The lookup table is indexed by the three
local digits, each in $\{0,1,i,-1,-i\}$. Of the assignments to all four
translates, 21,424 pass both tests for parity zero and 3,735,345 for
parity one. These intermediate counts use lexicographic order of
the four columns by field residues. Changing which two columns are
eliminated by determinants can change the counts. On each remaining
assignment, `one_ray` checks proportionality of the two residual
columns and looks up the normalized nonzero column in the full dictionary,
also accepting a zero residual. None succeeds. A constructed example
with a known choice of all four translates and a hidden fifth term
must succeed on each parity.

This proves $\chi(f^{\otimes5})\ge6$. No entry from a previous
enumeration is needed.

## From eight terms to four

Assume a shortest seven-site expansion with $k\le8$ terms. For **any**
nonidentity signed Pauli $p$, the vector
$F_p=\Pi_p f^{\otimes7}$ has rank at least six. Indeed, choose two
sites with unequal unsigned letters $A,B$, allowing one to be $I$.
If the word is constant, rotate one letter by $SH$ first.
Let $d_0=|01\rangle-|10\rangle$ and $d_1=(A\otimes B)d_0$.
Contract those sites with $\langle d_1|$. The translated product in
$p f^{\otimes7}$ gives zero by antisymmetry, whereas the unshifted
product gives a nonzero multiple of $f^{\otimes5}$. The latter follows
because $Af$ and $Bf$ are independent, since $f$ is not a Pauli
eigenstate. This proves the claim and forbids three columns sharing
any signed check.

By (1) there is a shared even check $-p$. Precisely two columns are
killed at $p$, $k=8$, and the six survivors are minimum for $F_p$.
In particular **no three of these six can share three independent
checks** in the code, by common lifting to the original eight.
These conclusions apply to every shared even check. Normalize $p$
to a signed $Z$ word of weight two, four or six on the first sites.

The outcome $p=-ZZ$ is impossible. On the first pair the odd part is
$z(|01\rangle+|10\rangle)$, so each of the six terms after projection
has check $+XX$ by minimality. In the even half each nonzero slice of
these terms has definite $XX$ sign by the lift rule. Both $XX$ signs
of the even half have nonzero target, with factors $1+z^2$ and $1-z^2$
multiplying $f^{\otimes5}$. They require at least twelve contributions
in total. The six terms can contribute at most six and the two hidden
terms at most four more.

For each remaining $p$, look at the signed even checks of the six
columns in the $p$ code. By (1) they must account for at least five
shared incidences. If $-q$ is shared, then
$$
 H_{pq}=\Pi_q F_p
$$
has rank at most four. The word $q$ commutes with $p$ and is independent
of it. We identify $q$ and $pq$ with the product sign included. We next
give a complete census of the possibilities needed for $H_{pq}$.

### Integer expectations

For even $u$ on seven sites let $e(u)=\pm27\cdot3^{-\mathrm{wt}(u)/2}$,
using the sign of $u$. This is 27 times its normalized product-state
expectation. For the signed group $G$ of chosen commuting even outcomes,
set
$$
 e_G(u)=\sum_{g\in G} e(ug),\qquad A=e_G(I).
$$
Use $u$ in the even commutant. The squared norm fraction of the outcome
is $A/(27|G|)$, and its normalized expectation on $u$ is $e_G(u)/A$.
These follow by multiplying the projection averages. For $A>0$,
a value $A$ or $-A$ identifies a further check with its sign.

`Table` in `spin.hpp` computes these sums. It starts with all 8,128
unsigned even words and uses the least unsigned representative in
each commutant coset. Values on the other representatives use the
product sign. With $n$ logical bits there are
$2^{n-1}(2^n-1)$ representatives including identity. To see the count,
the signed weight-parity sum on all seven-site labels is $(1-3)^7$.
On the commutant it is the average, over $g\in G$, of the sums twisted
by the commutator with $g$. Translation by $g$ gives the same sum for
each twist, since weight parity has the commutator as its polar form
and $g$ is even. Divide by $|G|$ for the quotient and combine with
$4^n$ total labels. A second check is
$\sum_u e_G(u)^2=2^{n-1}A^2$ on the representatives. The equally
weighted mixture of the outcome and its orthogonal spin reverse has
purity $1/2$, the same even expectations and zero odd expectations.

All five first outcomes have no extra checks. For each, the calculation
tries both signs on all 2,015 other even representatives, with no
further symmetry reduction. Every $H_{pq}$ is nonzero.

### If the second outcome has no extra check

Every subsequent nonidentity even measurement leaves a nonzero spin
plane and needs at least two columns. Thus three terms or fewer for
$H_{pq}$ are impossible by (1), since a shared even check would leave
at most one term on the opposite outcome. In four terms, no three can
share an even check. At least five **distinct** shared checks are then
required by (1).

Suppose $-r$ is shared. On outcome $r$ the two survivors span the spin
plane. It is the plane of either surviving stabilizer and its spin
reverse. In particular every even Pauli expectation on this outcome
is $0,1$ or $-1$, by the Pauli expansion of the plane projector and
equality of the two spin expectations. `pair_outcomes` keeps $r$ only
if for every even representative $u$ commuting with $r$,
$$
 e_G(u)+e_G(ur)\ \in\
 \{0,\ \pm(A+e_G(r))\}.
$$

There are four logical bits after measuring $r$. The two survivors have
three independent even checks in common there. At least two lift in
common before $r$. Call their opposites $s,t$. Then $s,t,-st$ are
opposites of shared checks too. They are distinct, commute with each
other and with $r$, and are independent of $r$ individually. Each
$y$ among these three satisfies
$$
 A+e_G(r)+e_G(y)+e_G(ry)=0
$$
because the joint $(r,y)$ sector is empty. The two original terms
killed at $r$ cannot contribute and the other two are killed at $y$.
`has_triangle` searches for such a triple. Repeated removal of
outcomes having no such triple in the current list is safe, since
the actual opposites of shared checks would support one another.
`possible_four` rejects when fewer than five remain.

### If there are extra checks

The table identifies all the extra even checks. There are no odd ones
by spin reversal. One extra generator leaves four logical bits. Except
for the Bell cases described next, `EmptyLists::exclude` selects the
four-bit chart of these checks and applies `Vocabulary`. It obtains no
possible column. Reuse occurs only for equal two-dimensional row
spaces in exactly the same coordinates, checked by field elimination.
There are four distinct row spaces in this calculation.

Two extra generators occur only with $p$ of weight four and $q$ local
to the first four sites. For each such $q$, `Census::record` checks
that $q$ and both extra generators give a signed group $M_q$ of size
eight modulo $p$ supported there. It verifies its action on both
coefficient columns. Together with $p$ this fixes a local stabilizer ray,
so $H_{pq}$ is that ray times a nonzero scalar times $f^{\otimes3}$.
Its rank is three. No larger extra groups occur.

Here is the complete output of `Census::run`, with identities omitted
at the right of each first word. The first two numeric columns are
exclusions. The last three are possibilities retained at this step.

| $p$ | Spin test | Empty dictionary | Bell | Local rank three | Other |
|---|---:|---:|---:|---:|---:|
| $+ZZ$ | 3,940 | 90 | 0 | 0 | 0 |
| $+ZZZZ$ | 3,984 | 15 | 27 | 4 | 0 |
| $-ZZZZ$ | 3,977 | 12 | 27 | 14 | 0 |
| $+ZZZZZZ$ | 3,983 | 0 | 45 | 0 | 2 |
| $-ZZZZZZ$ | 3,983 | 0 | 45 | 0 | 2 |

The last column consists of $q=\pm X^{\otimes6}$ modulo $p$. There
are no extra checks there and each outcome requires at least four
terms. The first row already excludes $+ZZ$ as a first outcome,
since there is nowhere for a shared even check of the six to occur.

## Resolving the Bell outcomes

Write $p=(-1)^\epsilon Z^{\otimes w}$ on the first $w$ sites.
The Bell column in the table has a simple description, tested by
`bell_label` on both $q$ and $pq$.

* For $w=4$, one representative of $q$ is a negative word on two
  of the last three sites. Move the pair to sites five and six and
  rotate its letters independently by powers of $SH$.
* For $w=6$, one representative is a negative word on two of the
  first six sites, with equal letters. A permutation in these six
  suffices to move the pair to sites five and six.

In both cases we have $q=-XX,-ZZ$ or $-YY$ on that pair. Use the
unnormalized Bell vectors
$$
 B_{ab}=|0,b\rangle+(-1)^a|1,1\oplus b\rangle .
$$
The $XX,ZZ$ eigenvalues are $(-1)^a,(-1)^b$ and $YY=-XX\,ZZ$.
The contraction with $B_{11}$ vanishes on the target by antisymmetry.
Each $q$ selects this zero sector and exactly one of the other three.

In Bell coordinates the first four bits have parity $h=\epsilon$ for
$w=4$ and $h=\epsilon\oplus b$ for $w=6$. Decode the first bit as
$h\oplus x_2\oplus x_3\oplus x_4$. This is a **single affine change**
across the outcomes, so the slice rule applies to the free bits in
these coordinates. In order $00,10,01$ the three nonzero contractions
are
$$
  (1+z^2)V_{h(0)},\qquad (1-z^2)V_{h(0)},\qquad 2z V_{h(1)}. \tag{2}
$$
All three require at least four terms.

Suppose $-q$ is shared in the six-term list for $F_p$. At most four
survive at $q$, so exactly four do, and they form a minimum list.
They are individually fixed to the nonzero Bell sector there. Thus
the $11$ sector is zero **on every one of the six terms**, including
the two killed by $q$. An affine subset of the two Bell bits avoiding
$11$ has size at most two. The six terms therefore supply at most
twelve slices. Equality is required by (2). Every term joins two
sectors, each sector has four terms, and each pair of sectors shares
exactly two. Indeed the three pair multiplicities have all three
pairwise sums equal to four.

### Keeping the weights

For a term $c\,r$ with representative $r$ in the unit gauge and
coefficient $c=c_0+c_1z$, keep the key
$$
 \left(\text{unsigned Pauli group of } r,\quad
          [(c_0,c_1)]_{\{1,-1,i,-i\}}\right). \tag{3}
$$
The second entry identifies pairs only up to simultaneous multiplication
by a fourth root of unity. This is stronger than keeping a projective
direction. Two nonzero slices of the same term must have equal keys,
since a Pauli permutes the entries with fourth-root phases. The Bell
bras have the same normalization on every outcome. The necessary
equality persists in the field. The functions `unsigned_group` and
`phase_class` compute the two entries.

In `matching.hpp`, `catalogue` checks that each target in (2) has
the plane of the corresponding $V_h$, and solves for both coefficient
columns of every independent four. The scaling factors in (2) enter
these solves. Index the sectors by $0,1,2$ in the order of (2).
For each row of four terms, `index_rows` assigns two to each other
sector, in increasing order of destination sector. Order the two
terms of a given pair by their indices on their **first** appearance
only. Try both orders on their second appearance. This convention
keeps every bijection, including those with repeated keys.
`bell::exclude` joins the rows by equality of the two ordered keys on
each of $01,02,12$.

There are no matches for $w=6$ or for positive $p$ of weight four.
For negative $p$ of weight four there are 576. On each match
`check_six` inverts the Bell transform on each joined term, omitting
the common factor $1/2$. It checks the sum against $2F_p$ on all 128
entries. For each of the six terms it obtains 128 physical signed
checks, including $p$, from a nonzero coefficient column and tests
each check on both coefficient columns.

For a putative actual list these computed checks are exact. Each
inverted term would be a scalar times a stabilizer in the unit gauge.
Its reduction is nonzero, as its two occupied Bell slices have nonzero
solved coefficient pairs and the Bell transform is invertible. On
a nonzero component the common scalar cancels in a Pauli check.
Equality between elements of $\{0,1,-1,i,-i\}$ is reflected by
reduction. Equivalently, the 128 checks of an actual ray would all
persist, exhausting the computed list.

In **every** match some three terms have at least sixteen common
physical signed checks. Modulo $p$ there are at least three independent
ones. One lifts in common on three original columns, which was
forbidden. This completes the Bell exclusions.

For $w=6$ only two signed possibilities for $q$ remain. Each requires
at least four survivors, so its opposite can occur on at most two
columns. The resulting two incidences fall short of the five required
by (1). We have now proved that every signed even check shared by two
of the original eight columns has weight four. In the corresponding
six-term expansion **every** shared even check is in the local column
of the census, with its sign reversed.

## The local outcomes

Fix $p=\pm Z^{\otimes4}$ and work modulo $p$. Call a check local if
supported on the first four sites. Write $\mathcal A$ for the list of
$t=-q$ from the local column of the census, of size four or fourteen.
For each such $t$ the group $M_q$ above is the full local signed group
fixing $H_{pq}$, since together with $p$ it fixes a ray on those four
sites. Its elements are all even.

For the six columns write $G_j$ for their groups of local even signed
checks, including identity. All shared even checks belong to
$\mathcal A$. Suppose $t=-q$ is shared. It kills either two or three
columns at $q$, since $H_{pq}$ has rank three.

Call a surviving column good at $q$ if its image is fixed by all of
$M_q$. With three survivors all are good by minimality. The next
argument supplies a restriction almost as strong for four survivors.

### A coloring of minimum triples

For $f^{\otimes3}$ write a term's coefficient in the unit gauge as
$c=c_0+c_1z$. Introduce the projective coordinate $d=v/u$ by
$$
    c/z=u\bar z+v,\qquad
    u=c_0,\qquad v=c_1+(1-i)c_0 .
$$
Here $1/z=\bar z+1-i$, and $u=0$ means $d=\infty$. A nonzero
Gaussian rational rescaling leaves $d$ unchanged.

`color_test` solves on all 72 triples. In the field there are just six
directions. Partition them into the three colors
$$
   \{0,\infty\},\qquad \{1,-1\},\qquad \{i,-i\}.
$$
The test verifies two properties.

* Each triple uses all three colors.
* Each of the 108 unsigned Pauli groups appearing among the terms
  has just one color, across all occurrences.

These are valid coloring rules for actual triples. Equal projective
directions have zero cross determinant and the computed pairs are
nonzero by `solve`. So equal actual directions always get the same
color, even if a scalar comparing two of them has a denominator we
have not bounded. The first property will control four survivors.
The second will matter at the very end.

### Four survivors

If all are good, keep them. Otherwise choose a violated check $S$ of
$M_q$ independent of $q$. In the code of $p,q$, take local Clifford
coordinates on the first four sites putting $S$ on one bit and the
remaining independent check on a second bit, both with positive $Z$
sign. We can use Gaussian rational matrices throughout by omitting the
common normalizations of Hadamards. On the first bit write the four
weighted columns as $(a_j,b_j)$, so
$$
   \sum_j a_j=h,\qquad \sum_j b_j=0,\qquad
   h=\lambda |0\rangle\otimes f^{\otimes3},\quad \lambda\ne0 .
$$
The same $\lambda$ applies to all the operations below. There are at
least two nonzero $b_j$.

For **each** $j$ with $b_j\ne0$ there is a contraction killing column
$j$ and preserving $h$. If $a_j=0$, take the first slice. Otherwise
$a_j=P b_j$ for a Pauli with a fourth-root phase by the slice rule.
Apply $(a,b)\mapsto a-Pb$ to every column. This is a controlled Pauli
followed by a stabilizer bra. Indeed controlled $X$ and controlled $Z$
are Clifford, and a fourth-root control phase is a phase gate power.
The remaining three images form a minimum expansion of $h$. They all
have the fixed second bit, so removing that bit and dividing by
$\lambda$ gives a minimum triple for $f^{\otimes3}$.

Any index present in two such triples receives the same color in both.
Before removal it has one fixed weighted stabilizer column. The two
operations take a Gaussian representative of that column to Gaussian
multiples of unit-gauge representatives. After division by the same
$\lambda$, their coefficients therefore have the same direction.
If at least three indices were removable, every pair of the four
indices would occur together in some triple. Four pairwise different
colors are impossible.

Thus exactly two $b_j$ are nonzero. The other two columns are good,
since they are unchanged by either removal after the fixed bit is
dropped and the resulting triple is minimum. The two exceptional
columns sum to a **single nonzero stabilizer term** fixed by $M_q$.
In fact their second slices cancel, and the sum of their first slices
is exactly the third term in a removal triple.

### Consequences before measuring $q$

A good survivor already carries at least two independent checks of
$M_q$ before $q$. If $q$ itself is fixed, all three are present.
Otherwise each of the four elements of $M_q$ modulo $q$ lifts to one
of its two representatives. Both are in $M_q$ and they differ by
multiplication by $q$. Thus our necessary test for a good survivor is
$$
 M_q\subseteq G_j\quad\text{or}\quad
 q\notin G_j\ \text{ and }\ |G_j\cap M_q|\ge4 . \tag{4}
$$
Any two good survivors therefore share a nonidentity member of $M_q$
by dimension in its three-dimensional binary group.

The two exceptional survivors, if present, sum after $q$ to a
stabilizer term on five logical bits. By the splitting rule they share
at least three independent checks there, at least two of which can
be chosen even. Lifting through $q$ gives at least one common even
check independent of $q$ before the measurement. It must be local,
since all shared even checks of the six are local. It commutes with
$q$ and fixes the sum of the two images, hence fixes the local ray
of $H_{pq}$ and belongs to $M_q$.

Join two survivors when they share a nonidentity member of $M_q$
before $q$. We have proved two necessary conditions.

* With three survivors, all three satisfy (4) and all pairs are joined.
* With four, they admit a partition into two joined pairs with both
  ends of at least one pair satisfying (4).


## Enumerating the local groups

There are just three logical bits on the first four sites once $p$ is
fixed. In `local.hpp`, `groups` takes all 35 nonidentity unsigned even
local words commuting with $p$ modulo $p$. Starting from the identity,
adjoin either sign of any independent commuting word, close under
multiplication modulo the **signed** $p$, and remove duplicates.
This gives 731 signed groups, respectively 1, 70, 420 and 240 in
dimensions zero through three.
Extending once more gives none. Every possible $G_j$ occurs, since
its generators can be adjoined in order.

Here are the details of the search over six groups. It uses only
necessary conditions, so it can also retain configurations that do
not arise from stabilizers.

1. For each group $G$ keep the subset $G\cap\mathcal A$, called its
   shape. For each shape record the union, over all groups of this
   shape, of the outcomes at which a survivor passes (4). This can
   only enlarge the set of possible good survivors. Membership in
   $-q$ determines exactly which columns are killed. Every
   nonidentity label shared by any two columns is in $\mathcal A$
   when we restrict to even checks, so the shapes also determine all
   joins and all pair intersection sizes.
2. `choose` tries all nondecreasing lists of six shapes, with
   repetitions allowed. No label may occur on four columns. Each
   pair intersection size, including identity, must be a power of
   two since the intersection is a group. Only these two restrictions
   are imposed while building the list.
3. `assess` counts the incidences in (1). A label on two columns
   contributes one, a label on three contributes three. At least
   five are necessary even if all signs are compatible. For every
   repeated label, `outcome` tests the joins and possible good flags
   just proved. No triple can share seven nonidentity checks, by the
   lifting restriction after the first measurement.
4. For each multiset, `refine` tries all choices of the original
   groups for the six shapes until one works. No extra nonidentity
   label may repeat. For each repeated $t$ require (4) for all
   three survivors or for at least two of four, as appropriate.
   These tests now use the same choice of group at all outcomes.

The visit count is the number of calls of `assess`. The next column
counts the multisets that pass its tests and the last counts those
for which `refine` also succeeds.

| First outcome | Shapes | Visits | Multisets | With groups |
|---|---:|---:|---:|---:|
| $+ZZZZ$ | 10 | 986 | 7 | 0 |
| $-ZZZZ$ | 75 | 130,010,842 | 64 | 12 |

## The last four sectors

On **every** remaining multiset `finish` checks the following facts.
The first outcome is negative. For some pairing $ij,kl$ of the first
four sites the repeated checks, modulo $p$, are precisely
$$
     X_iX_j,\quad Y_iY_j,\quad X_kX_l,\quad Y_kY_l. \tag{5}
$$
Each occurs on three columns. Each column carries two of them and
all six two-element subsets occur.

Read the joint Bell coordinates on these two pairs. The product of
(5) is $Z^{\otimes4}$, which acts by $-1$ on this code. A term with
two of the signs fixed positive can therefore occur only in the two
sectors in which exactly one of the other signs is negative. It
cannot contribute in a sector with three negative signs. There are
four sectors with a single negative sign, and each occurs as a
possible endpoint of three terms. Moreover **every pair of these
four sectors** is the pair of possible endpoints of one term, by
taking complements of the two-element subsets above.

When $XX$ and $YY$ are both positive on one pair, its Bell bra
contracts $f\otimes f$ to $2z$. When just one sign is negative the
factor is $1+z^2$ or $1-z^2$. Thus the four contractions, two of
each type, are
$$
       2z(1+z^2) f^{\otimes3},\qquad 2z(1-z^2) f^{\otimes3}. \tag{6}
$$
`check_bells` verifies the signs, factors and all possible pairs of
endpoints. All four contractions have rank three. Consequently each
term is present at **both** of its endpoints, and each contraction
is a minimum triple.
There must be a term joining two sectors of different types.

Divide each sector by its factor in (6), and call the coefficients
of this term in the resulting triples $c_+$ and $c_-$. The slice
rule gives the same unsigned Pauli group on both ends. Hence the
two coefficients must have the same color. But up to a fourth root
of unity,
$$
 c_-=\frac{1+z^2}{1-z^2}c_+
     =\frac{1+i}{2}(1+\bar z)c_+ .
$$
Multiplication by $1+\bar z$ sends $u\bar z+v$ to
$(v+iu)\bar z+(v-iu)$. Thus the action on the projective coordinate is
$$
             d\longmapsto\frac{d-i}{d+i}.
$$
It cycles the three colors in the order displayed above. This
identity is checked symbolically by `check_bells` and the color
change is checked by `color_test`. The transformation on pairs has
determinant $2i$ and stays invertible in the field. Therefore the
colors must also be different.

There is a direct check of the same obstruction. `opposite_scales`
solves for the actual weights in (6) on each of the 72 triples.
For each type this gives 216 distinct keys (3). The two sets are
disjoint even though a term joining the types needs the same key
at both ends.

This contradiction excludes every expansion of seven copies with
at most eight terms over $\mathbb C$. Contraction and the four-copy
identity now give
$$
  9\ \le\ \chi(f^{\otimes7})\ \le\ \chi(f^{\otimes8})\ \le\ 9 .
$$

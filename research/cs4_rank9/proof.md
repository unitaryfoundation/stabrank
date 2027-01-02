# The exact stabilizer rank of four controlled-S states

**Claim.** With arbitrary complex coefficients,
$$
  \chi(c)=9,\qquad c=f^{\otimes 4},\qquad
  f=(1,1,1,i)^T/2.
$$
The rank-nine upper bound is in `bounds/CS-m4-upper-9.json`. This proof excludes eight columns. We use Yuchen Liu's three-copy lower theorem $\chi(f^{\otimes3})\ge6$ as a cited lemma. Its statement, proof and separate checker are in `bounds/CS-m3-lower-6.json`, `research/cs_cube_lower_six/README.md` and `verify_challenge/cert_cs_cube_lower_six.py`. No intervening four-copy lower bound is needed.

Run `python verify_challenge/cert_cs4_rank9.py` from the repository root with the challenge dependencies and a C++20 compiler supporting 128-bit integers. It checks the 256 target entries, compiles two programs and recomputes the four-copy calculation in an empty temporary directory. The proposed normal forms in `measurements.py` are conveniences for organizing the work. Their equivalences, ranks and weighted decompositions are all checked. The proof adapts the method of commuting projections of Dev D. Goyal, with integer operations from the existing `research/cat_m10_rank9/{ket,exact2,four}.hpp`. Several measurement-basis and list techniques are shared with our nine-qubit cat calculation. This checker has no dependency on that result or its code.

Here is the structure. A projection killing two terms must leave at least six. A coefficient lattice and a search over measurement bases force such a projection, then another one on the six survivors. After the two projections there are only 14 types of states to consider. For 13 of these we find every possible weighted quartet. Matching sectors of different measurements then rules out their simultaneous lifts. A divisibility argument handles the last of the quartets. The remaining type, with a rank-three expansion, is treated by a local rigidity and incidence argument.

## Checks and slices

Use binary masks, writing $+$ for exclusive-or on labels. A signed Hermitian Pauli acts as
$$
 P|y\rangle=\pm i^{|x\land z|}(-1)^{z\cdot y}|y+x\rangle .
$$
We record it as $\pm(x+2^n z)$ on $n$ bits, with label zero reserved for the identity. Two labels commute if $x\cdot z'+z\cdot x'=0$ in the binary field. A **check** of a vector fixes it with eigenvalue $+1$. A shared check always excludes the identity and any checks already decoded. The unsigned group of a stabilizer ray is a maximal isotropic space $L=L^\perp$ of dimension $n$. An assignment of compatible signs to a basis determines the ray. Its projector is $2^{-n}$ times the sum of the signed group elements, by multiplying the $n$ commuting single-check projectors. For unit rays $v,w$, taking the trace of the product gives
$$
 |\langle v,w\rangle|^2=2^{h-n}
$$
when signs agree on the whole unsigned intersection of dimension $h$, and zero otherwise. The relative signs form a character, so a disagreement decreases the dimension of the *signed* intersection by one.

In computational coordinates the diagonal checks impose an affine support. The remaining generators translate transitively on that support, with each amplitude ratio a fourth root of unity times a linear sign. Integrating along an ordered basis gives a constant times $i^{d\cdot t}(-1)^{q(t)}$, with the exponent of $i$ read over the integers and $q$ binary quadratic. Conversely these formulas give stabilizer vectors by affine coordinate changes, phase gates, controlled signs and Hadamards. A **column** below means a ray with a chosen representative, and a **term** includes its nonzero complex coefficient.

Measuring a signed label $p$ means applying $\Pi_p=(I+p)/2$. A Clifford change of coordinates makes this a one-bit selection. Thus a surviving stabilizer term stays a stabilizer term. Decoding the fixed bit preserves rank, since reattaching it is also a stabilizer operation. The same applies to several commuting labels. Contraction with a stabilizer bra cannot increase rank. In `Split`, a diagonal measurement simply selects a parity. For nonzero flip $x$, pair $y$ with $y+x$ using a zero pivot bit on $y$, remove the known Pauli phase from the second amplitude, then take sum and difference. The two halves have the same Clifford coordinates. The inverse routine `join` returns twice the initial vector in both conventions.

We will use four elementary facts.

* A minimum expansion is linearly independent. For a Gaussian-rational target and representatives, its coefficients are in $\mathbb Q(i)$ by a nonsingular minor. Every check $S$ of the target fixes every column. Indeed $\Pi_S$ cannot kill any term. If a column had a check $R$ anticommuting with $S$, then $\Pi_S\Pi_{-R}$ would kill that column and take the target to half itself. Hence $S$ commutes with the column group and belongs to it with the positive sign.
* If the two slices of a term are $(v,w)$ with $v\ne0$, then $w=0$ or $w=i^kPv$. A generator flipping the bit gives this relation. Conversely a phased controlled Pauli gives such a lift. For $v$ of length $d$ the list `shifts` has $4d+1$ entries, by quotienting Paulis by its stabilizer.
* If $l$ surviving terms have $h$ independent common signed checks after one measurement, they had at least $h-l+1$ before it, independent of the measured label. Use the same decoded Pauli on both halves as a section. Each column lifts the common group through that section with a possible factor of the measured check, determined by a binary linear functional. This follows by restriction of the commuting subgroup of its stabilizer. If the measured check already fixes the column either lift works. Equating the $l$ choices costs at most $l-1$ dimensions. The same argument for one column shows that a measured label can increase a pair's unsigned intersection by at most one.
* Two distinct nonparallel terms summing to a stabilizer term have at least $n-2$ common signed checks on $n$ bits. To see this, project opposite any check of the sum. Either both vanish or the two images are proportional. In the latter case the preceding lift bound gives $(n-1)-1$. If both vanished for every check, both original rays would equal the sum ray. This also covers a split of a ray into proportional terms, which has all $n$ checks in common.

## What can disappear in the first measurement?

Suppose $c$ has an expansion with at most eight terms. If fewer, append copies of a column with coefficient zero to reach eight positions. In discussing checks we always use the selected ray at each position. The case without a shared check therefore has eight nonzero terms.

For each nonidentity two-bit Pauli $R$ there is a stabilizer bra $\langle b|$ with
$$
 \langle b,f\rangle\ne0,\qquad \langle b,Rf\rangle=0 .
$$
The function `local_tests` checks this on the 60 rays, consisting of four points, six lines with four relative phases each, and 32 full planes. There are six rays perpendicular to $f$. On any block where a nontrivial signed Pauli $p$ acts, choose $R$ to be that factor. Contracting $\Pi_p c$ on the block with this bra gives a nonzero multiple of $f^{\otimes3}$. Thus for *every* such $p$,
$$
  \chi(\Pi_p c)\ge6.
$$
In particular no three of the original columns have a shared signed check. For a pair sharing $-p$ the six survivors give a minimum expansion of $F_p=\Pi_p c$, on seven logical bits. In this case none of the six terms is zero.

### Symmetry and first types

Each permutation $A$ of the four physical strings of a block is affine over the binary field. Put $e(x)=x_1x_2$. The map
$$
 |x\rangle\longmapsto i^{e(Ax)-\epsilon e(x)}|Ax\rangle
$$
fixes $f$ if the input coefficients are first conjugated for $\epsilon=-1$. We use the same choice of conjugation on all blocks. The phase polynomial has even quadratic coefficient modulo four, since the polarization of $e$ modulo two is preserved by every invertible two-bit linear map. Hence these are Clifford or antiunitary Clifford operations. We also permute blocks. The function `local` computes all signed images by acting on the four strings. The twelve nonzero-flip Pauli labels have expectation $\pm1/2$ and form one orbit when signed to have positive expectation. Both signs of the three nonidentity diagonal labels form one further orbit with expectation zero. These small facts are checked directly.

Let $w$ count blocks with a flip and $l$ blocks with only a nontrivial diagonal label. Code the signed *retained* outcome by $100w+10l+s$, where $s=1$ for negative expectation and zero otherwise. A canonical representative has $X$ on the first bit of each flip block and $Z$ on the first bit of each diagonal block, with overall sign $(-1)^s$.

Types 10 and 101 are impossible. The local factor after the measurement is a stabilizer ray in both cases, as checked on $+Z$ and $-X$. In the seven-bit code one local check remains. It fixes all six survivors by minimality, so at least three of their original columns carry the same lift, which is impossible. This leaves 16 first types, including 100.

## Gaussian arithmetic

Write $\pi=1+i$ and give a normalized stabilizer on an affine support of size $2^k$ amplitudes in $\{1,i,-1,-i\}/\pi^k$ on its support. We call this its Gaussian gauge. Clifford changes of coordinates can be taken over $\mathbb Z[i,1/2]$, by using Hadamards divided by $\pi$ in place of the usual normalization, as well as phase, controlled sign and affine gates. The remaining phase ambiguity in this ring for a unit vector in Gaussian gauge is a fourth root of unity, by unique factorization. The overlap of two such rays on $n$ bits, if nonzero, is a unit times $\pi^{h-n}$ by the squared overlap formula. In particular $\pi^n$ times the overlap is integral.

For every normalized stabilizer $b$ on eight bits in this gauge,
$$
 \pi^{12}\langle b,c\rangle\in\mathbb Z[i].
$$
If the support has dimension at most seven, 11 suffices in place of 12. In fact, write the $2^k$ support entries in affine parameters $t$. Removing the denominators $\pi^8$ and a unit times $\pi^k$ leaves a sum of products of factors
$$
  1+(i-1)L(t)M(t)
$$
from each block, with $L,M$ affine binary, together with a stabilizer phase. In the integer polynomial of a binary parity a degree-$j$ coefficient with $j\ge1$ is divisible by $2^{j-1}$. This follows by expanding the product of $1-2t_i$. The degree-$j$ coefficients in each displayed factor are therefore divisible by $\pi^{\lceil j/2\rceil}$. For a fourth-root linear phase and a quadratic sign the stronger $\pi^j$ suffices. The weaker estimate persists under products and $t_i^2=t_i$. Summation supplies a factor $2^{k-j}$ for a degree-$j$ monomial. The total numerator is divisible by $\pi^{\lceil k/2\rceil}$, giving the result since $4-k+\lceil k/2\rceil\ge0$, with strict inequality for $k\le7$.

The same overlap statement holds for an unnormalized projection of $c$ with any number of signed checks measured and decoded, by lifting the bra through the normalized embedding into the original space. A diagonal nonidentity first check forces the stronger statement since every lifted bra then has physical support dimension at most seven. When we refer to the unnormalized projection, we keep its norm after postselection. The integer vectors used in the code track separately the powers of two removed by the split convention.

## Isolating one of eight columns

Work over the binary field in a symplectic space of dimension $2n$. All the groups below are unsigned Lagrangians. Single out a column with group $A$. Among the other columns suppose we have $n-1$ groups to hit. We want one label in each, mutually commuting and linearly independent modulo $A$. We prove this is possible at $n=8$ if the groups of all eight columns have pairwise intersection dimension at most one, with no nonzero vector common to three groups.

Here are the rules for choosing a label. For the other groups $L_j$, set $H_j=A\cap L_j$ and $h_j=\dim H_j$. Select a group $L_p$, choose $u\in L_p\setminus A$, drop that group and replace the space by $u^\perp/\langle u\rangle$. The new parameter is $n-1$. Replace every retained group $L$, including $A$, by the image of $L\cap u^\perp$ there. This is Lagrangian by dimension counting. Subsequent choices lift to commuting labels from their prescribed original groups. Any dependence modulo $A$ would reduce to a dependence in the quotient, since all chosen labels commute with $u$ and $u\notin A$.

Each pairwise intersection dimension can increase by at most one. Two representatives of a common image differ by zero or by the selected label. If $u$ pairs nontrivially with the old intersection then its dimension drops by exactly one, since then $u$ is outside the sum of those two groups. We say that a choice **hits** $H_j$ when its pairing with $H_j$ is nonzero. Whenever $H_j\not\subseteq H_p$ a hit is possible, since $L_p^\perp=L_p$. Any two individually possible hits can be made simultaneously by setting two nonzero linear forms to one, even if the forms coincide.

In particular, when $h_p=0$, we may prescribe a hit on one line and require hits on up to three planes of dimension two. In the affine half of $L_p$ giving the first hit, each plane rules out at most a quarter of the choices. Without the prescribed line, up to three planes can also be hit simultaneously. Two useful details for this case are as follows.

* If also $h_i=h_j=0$, a common nonzero vector in the new $H_i,H_j$ requires $u\in A+(L_i\cap L_j)$. Indeed both lifted representatives must differ from the representative in $A$ by $u$. This rules out at most $2^{\dim(L_i\cap L_j)}-1$ nonzero choices when avoiding such a coincidence.
* If $h_i=0$, identify $A$ with the vertical group and $L_p$ with the horizontal group. Write $L_i$ as the graph of a symmetric matrix $T$. A nonzero line in the new $H_i$ is generated by $Tu$ in the old vertical coordinates, and it can occur only when $u^T T u=0$. The new vertical group is identified with the part of $A$ perpendicular to $u$.

We give the sufficient conditions in increasing order of dimension.

1. At $n=4$, three groups suffice if all three $h_j\le1$. We use only this finite assertion, with the direct test below.

2. At $n=5$, suppose one $h_p=0$ and the other three dimensions are at most two. Try to hit every nonzero intersection in one choice from $L_p$. This works with at most one line by the counting argument above. With two lines and a plane, the directions that pair to one on both lines are a nonempty affine space. Their linear span has codimension at most one, so they cannot all annihilate the plane. With three lines the only obstruction is that the three nonzero generators are distinct and sum to zero. In that case select one of the three line groups instead, hitting the other two. Thus the remaining dimensions are at most one.

   A second sufficient case at five has all four dimensions one, with the four nonzero generators having nonzero sum. Some line occurs just once, since otherwise the multiplicities would all be even. Choose that group as pivot. The three other generators remain nonzero modulo the pivot line. If their sum is zero modulo that line, then their original sum is either the pivot generator, excluded by hypothesis, or zero. In the latter case one must choose a different singleton pivot. Indeed the three then form a pencil of distinct lines. The total sum is the first pivot generator, so choosing any of these three as pivot yields a nonzero sum of the others modulo the new pivot line. Now all three hits can be made.

3. At $n=6$, suppose some dimension is zero, all others are at most two, and there are at most two planes. Require also that either a line is present or the number of planes is even. If a line is present, choose from a zero group, hitting that line and every plane. We have a zero and dimensions at most two at five.

   Otherwise there are three or five zero groups. Fix a horizontal complement and describe these groups as graphs of symmetric matrices $T_j$. Choosing the graph of $T_p$ as the new horizontal complement replaces each $T_j$ by $T_j+T_p$. For a plane with independent vertical generators $a,b$, write $R=ab^T+ba^T$. If a horizontal vector $u$ hits this plane, its new intersection line is generated by $Ru$, since this vector spans the part of the old plane perpendicular to $u$. For each remaining zero group, a new line, if present, is generated by $(T_j+T_p)u$. Choose $p$ so that
   $$
          S_p=\sum_{j:\,h_j=0}(T_j+T_p)+\sum_{\rm planes} R
   $$
   is nonzero. This is possible since the number of zero groups is odd and changing the pivot changes the sum by $T_p+T_q\ne0$. Indeed at six every pairwise intersection has dimension at most three by the two preceding reductions from eight. Require a nonzero row of $S_p$ to evaluate to one and hit both planes, if present. At five all remaining dimensions are at most one, and if all are one the sum of their generators is nonzero.

   Another sufficient case at six has all five dimensions one with at least two distinct lines. Choose from one group and hit a different line. This leaves one zero and dimensions at most two at five.

4. At $n=7$, first suppose there are at least two zeros, all other dimensions are at most two, and there are one or two planes. Choose a zero group and hit every plane. If any lines occur, hit one of them as well. This gives a zero, at least one line from an old plane, and at most two new planes since at most three old lines were present. Without lines we have at least three other zeros. Avoid a coincidence of two of them in addition to hitting the planes. The coincidence costs at most three choices since all pairwise intersections at seven have dimension at most two. We reach six with dimensions at most one, with at least two distinct lines if there is no zero. The same choice works when all six dimensions at seven are zero.

   Now suppose all dimensions at seven are at most one, with at least one zero and at least one line. Write $w$ for the number of lines, counting repetitions. Normally choose from a zero group. If $w$ is odd and the sum of the $w$ generators is zero, choose from a line group instead. There must be a different line. The number of hits on the remaining $w-1$ lines is always even, by the zero sum. Hit at least one and hence at least two, leaving at most two unhit lines.

   For the normal choice, the $1\le w\le5$ lines give nonzero linear forms on the pivot group. Choose a vector hitting a positive number of forms with the parity of $w$, leaving at most two unhit. To see this for odd $w$, prescribe that their sum evaluate to one. Each form then takes the value one on at least half the choices. Some choice has at least $w/2$ hits. For $w=2$ hit both. For $w=4$ work in the kernel of the sum. Some form is nonzero there, since otherwise all four would equal the same nonzero sum, which is impossible. A positive even number of hits suffices.

   In all cases a hit line produces a zero. The zero groups give dimensions at most one. The number of unhit lines is zero or two. An unhit line either persists or increases to a plane. Thus if exactly one plane occurs, a line is also present, as required at six.

   Finally, allow all six dimensions at seven to be one with six distinct generators and nonzero sum. Choose a pivot different from this sum. The five other lines give nonzero forms on the pivot group, with nonzero sum. Use the same odd case as above.

5. At $n=8$, the nonzero $H_j$ are distinct lines. If there are at least two, choose a group leaving at least two lines among the six others, choosing a zero group if there are exactly two. Each remaining line is hit by half of the vectors of the chosen group. For three to six remaining lines we can hit strictly more than half, since zero hits none. For two remaining lines hit both. This gives at least two zero dimensions at seven and at most two planes. With just one line at eight, choose a zero group and hit the line.

   With no lines at eight, the seven other groups are graphs. Choose the pivot so that the sum of the seven translated graph matrices is nonzero, by the same odd cardinality argument as at six. Require a nonzero row of the sum to evaluate to one and avoid coincidences among all six other groups, at a cost of at most fifteen choices out of 128. At seven this leaves dimensions at most one, and if all are one their generators are distinct with nonzero sum.

For the finite test at four, fix $A$ vertical. The projection of a group onto the horizontal coordinates has dimension $d=4-h$. Each group is specified by this subspace and a symmetric bilinear form on it. Indeed the vertical kernel is its annihilator, and commutation gives symmetry. The checker enumerates all 2,295 possibilities. It checks 4,001,792 ordered choices after the reductions below. As a sensitivity test it also finds an obstruction if the minimum horizontal dimension is relaxed from three to two. The group with smallest $d$ can be taken to be the horizontal span of the first $d$ coordinate vectors together with its vertical annihilator. A change of basis and then a symmetric shear eliminate its form. The other two groups range independently over the whole list subject to the stated dimension bounds. In each case the test requires a commuting triple with independent horizontal parts.

The resulting seven commuting labels span an isotropic space transverse to $A$. Extend it to a transverse Lagrangian by completing a symmetric matrix in a basis starting with the seven independent horizontal parts. Choose the seven eigenvalues opposite to those of the corresponding unwanted columns. The resulting stabilizer bra kills them all and has overlap of modulus $1/16$ with the selected column.

## Isolation on the smaller spaces

 For six such columns on seven qubits, each chosen column $A$ admits a stabilizer bra killing the other five and having overlap of modulus $2^{-7/2}$ with $A$. For four columns on $n\ge5$ qubits the same statement holds with modulus $2^{-n/2}$.

We construct mutually commuting labels, one in each of the other groups, independent modulo $L_A$. Extend their span to a Lagrangian transverse to $L_A$ and give them the signs that kill their respective columns. To see the extension, use coordinates $(x,z)$ with $L_A$ vertical. An isotropic space projecting injectively to the $x$ coordinates is part of the graph of a symmetric matrix. Take a basis beginning with the prescribed $x$ coordinates. The corresponding entries already agree by isotropy, so the remaining block can be filled symmetrically.

In the construction, choosing a label $u$ outside $L_A$ passes to the symplectic space $u^\perp/\langle u\rangle$. Each remaining group $L$ projects as $(L\cap u^\perp+\langle u\rangle)/\langle u\rangle$. A next choice in that group lifts to a label in $L$ commuting with all preceding choices. If choices stay outside the successive images of $L_A$, their lifts are independent modulo $L_A$. The intersection dimension of two projected groups goes up by at most one. Indeed, common vectors in the quotient have representatives differing by $0$ or $u$. If $u$ anticommutes with a common vector then the dimension decreases by one, since $u$ cannot lie in the sum of the two Lagrangians in this case. This already proves the four-column version when $n\ge6$. After $j=0,1,2$ steps the intersection dimension is at most $1+j<n-j$.

For the remaining cases we use a two-step observation. Suppose $A$ and $B$ are transverse on $n$ logical qubits, with $L_A$ vertical and $L_B$ horizontal. Let $L,L'$ be the two groups from which to choose. Suppose each meets either coordinate group in dimension at most $b$ with $n-2b\ge2$ and $n-2>b+1$. We can choose commuting $u=(x,z)\in L$ and $v=(y,w)\in L'$ with $x,y$ independent so that $A,B$ are still transverse after both choices.

In fact $d(u)=x\cdot z$ and $d(v)=y\cdot w$ are linear on the respective isotropic groups. Put
$$
 S(u,v)=z\cdot y+x\cdot w,\qquad
 T(u,v)=z\cdot y+d(u)d(v).
$$
Both $T$ and $T+S$ are nonzero bilinear forms. Each dot-product part has rank at least $n-2b$, and the added part has rank at most one. A union of two proper subspaces cannot fill a vector space. Choose $u$ outside both left kernels, so $x\ne0$. Then $S(u,v)=0$, $T(u,v)=1$ are consistent and admit at least $2^{n-2}$ choices of $v$. At most $2^{b+1}$ have $y$ in the span of $x$. The two by two matrix of dot products of the chosen $z,w$ with $x,y$ is symmetric and has determinant $T(u,v)=1$. This gives the asserted transversality. Indeed if a horizontal and vertical representative agree modulo the two choices, their difference is a combination of $u,v$. For the representatives to commute with the choices, the coefficients must be in the kernel of that matrix.

For four columns on five qubits, reserve a group $B$ meeting $A$ in a line if one exists. Pick from one of the other groups a label anticommuting with that line. It exists since the line cannot lie in three groups. This makes $A,B$ transverse. Choose next from the remaining group, which meets $A$ in dimension at most two on four qubits. Now $B$ meets $A$ in dimension at most one on three qubits, so choose from $B$ last. If no such line exists, reserve any $B$ and apply the observation with $(n,b)=(5,1)$ to the other two groups before the final choice.

For six columns, if every other group is transverse to $L_A$, reserve one as $B$ and apply the observation to two others, with $(n,b)=(7,1)$. Two further ordinary choices are possible since at step $j=2,3$ the intersection dimensions are at most $j<7-j$. The remaining $B$ meets $A$ in dimension at most two on three qubits, so the fifth choice works.

Otherwise reserve a group $B$ meeting $A$ in a line. Reserve a second group $D$ for step four. For step one choose from any third group a label anticommuting with the line of $A,B$ and also with the line of $A,D$ if present. Both required linear functionals are nonzero there, by absence of a triple intersection. Their prescribed values are both 1, so a solution exists even if the two functionals agree. This choice is outside $L_A$ and makes $A,B$ transverse. The two unused groups other than $B,D$ now satisfy the observation with $(n,b)=(6,2)$. After these two choices $A,B$ remain transverse. The intersection of $A,D$ is at most three on four remaining qubits, so step four works. Then the final choice from $B$ works. This proves the lemma.

## Measurement bases and coefficients

In each application take $h$ to be the unnormalized target on $n$ logical bits, $D=2^n$, $r=\sqrt D$ and $N=2^{12-n}\|h\|^2$. Suppose $K$ columns have no shared signed checks in any pair. Their unsigned groups meet pairwise in dimension at most one, with no nonzero vector common to three groups by the two possible signs. The preceding isolation results apply. Taking the overlap with an isolating stabilizer bra gives
$$
 h=\sum_j (X_j/\pi^{12-n}) A_j,\qquad 0\ne X_j\in\mathbb Z[i].
$$
In the stronger diagonal case $\pi$ divides each $X_j$. All columns use the Gaussian gauge.

For column $j$ let $a_j$ count nonorthogonal companions and $z_j=K-1-a_j$. The Gram matrix $G$ has off-diagonal entries zero or a unit times $1/\pi^n$. By charging each cross term to its two incident diagonal entries,
$$
 G\succeq \operatorname{diag}(1-a_j/r).
$$
All bounds here have $K-1<r$. The inverse inequality applied to the vector of target overlaps gives
$$
 DN\le \sum_j\frac{|\pi^{12}\langle A_j,h\rangle|^2}{1-a_j/r}.
$$
Hence some column is an eligible center, meaning
$$
 K |Y_0|^2\ge N(D-a r),\qquad
 Y_u=\pi^{12}\langle A_u,h\rangle .
$$
Here $A_u$ ranges over the simultaneous eigenbasis of the center's unsigned group, with signs labeled by the binary characters $u$ relative to the center $A_0$, and $a,z$ refer to the center. One common unit on the entire transform may be ignored.

This eigenbasis can be chosen with Clifford phases. In its coordinates multiplied by $\pi^n$, a nonorthogonal companion has unit entries everywhere. An orthogonal companion has entries a unit times $\pi$ exactly on a hyperplane $\ell(u)=1$, zero elsewhere. These assertions follow from the overlap formula and the unique nontrivial common unsigned label in the second case. The $z$ functionals are distinct, since equal ones would give a shared signed check. Orient full-support columns to have scaled entry 1 at the origin.

Delete the origin. Before deletion the $K-1$ scaled companions have Gram matrix bounded below by $(D-(K-2)r)I$. Deletion subtracts a positive matrix of norm $a$. Writing $L=D-(K-2)r-a$ and $S=DN-|Y_0|^2$, we obtain
$$
 L\sum_{j\ne0}|X_j|^2\le S,\qquad
 L|Y_u|^2\le (a+2t)S\quad(u\ne0),
$$
where $t$ is the number of active orthogonal companions at $u$. The second bound is Cauchy's inequality. Labels requiring all $z>0$ active force all their functionals to vanish on the span of pairwise differences. If the span has size $m$, at most $D/(2m)$ distinct functionals are available, or none if a forced label belongs to the span. On the span itself only $a$ companions contribute. When $a=0$ a nonzero common kernel label must have zero amplitude since here $z<n$.

### Covering the physical bases

We do the first two searches in the original eight bits. Use a support direction $U$ of dimension $k$ with a chosen basis, completed by a complementary basis. The basis states in the direction $U$ have the form
$$
 |o+Ut\rangle\ \text{with amplitudes}\quad
 \pi^{-k} i^{d\cdot t}(-1)^{Q(t)+b\cdot t}.
$$
Here $o$ ranges over the complements, $b$ over binary linear signs, $d$ is binary and $Q$ is squarefree homogeneous quadratic on $k$ binary variables. The $256$ choices of $(o,b)$ for fixed $(U,d,Q)$ are a Clifford basis by Walsh transform, diagonal phase and affine coordinate change. Every stabilizer ray and its signed variations occur.

It suffices to take $d=0$. The target symmetry translating $x$ to $x+v$ changes phase parity by the linear functional with polar form
$$
 B(v,x)=\sum_j(v_{a_j}x_{b_j}+v_{b_j}x_{a_j})
$$
up to a constant. This is nondegenerate, so its restriction to $U$ can cancel any phase parity. Recentring the coset coordinates only changes linear signs in a real quadratic phase. Next use block permutations and invertible linear maps on each two-bit block. A block map $T$ can be applied as the affine permutation fixing the exceptional string $11$ with linear part $T$. It therefore preserves the target with no phase change. This gives a group of order $24\cdot6^4=31104$. The code in `tiles` enumerates binary subspaces by reduced echelon matrices and retains representatives for these actions. It checks orbit totals against the full enumeration. For each representative it computes the induced stabilizer of the direction and takes the orbits of the alternating bilinear forms polarizing $Q$. Linear signs from a change of basis or origin are already included. The form enumeration uses a visited bit for every one of the $2^{k(k-1)/2}$ inputs. Failure to use some symmetries can only give extra cases.

For each remaining direction and form, unnormalized Walsh transforms of the target phases times the quadratic signs give entries $f_u$. Thus $Y_u=f_u\pi^{4-k}$ up to a common unit. In particular $|Y_u|^2\le 16\cdot 2^k$. For both searches it is enough to take $k\ge4$ as shown below. The sum of orbit sizes including all phase parities is 163,198,454,784 unsigned bases over dimensions four through eight. There are respectively 80, 52, 20, 4 and 1 direction representatives and 1,734, 7,440, 20,368, 26,175 and 13,056 form representatives after summing over those directions.

### Eight columns

Here $D=256$, $N=16$, $r=16$. The Gram bound gives $\sum|X_j|^2\le 256/9$, hence at most 28. Write $M=\max|X_j|^2$. We use the following stronger selection.

* For $M\le2$, take the largest target overlap among the columns. Since $|\sum_j \overline{X_j}\pi^{12}\langle A_j,c\rangle|=256$, this gives $|Y_0|^2\ge512$.
* Otherwise $M\ge4$, by the sums of two squares. Choose a column with coefficient norm squared $M$. The triangle inequality gives $|Y_0|^2\ge M(16-a)^2$.

Both choices have $|Y_0|^2\ge16(18+2z)$, so $k\ge4$. The largest squared entry in the enumeration is 625, giving $M\le625/81<8$ and leaving only 4 and 5 in the second case. The off-center bound uses $L=153+z$. There are 83 possible centers after the size and activation tests.

The code in `eight` enumerates the coefficients in the two cases, sorting within the two groups of companions and choosing the orthogonal coefficients modulo units. In the first case it permits either small size up to 2. In the second it enforces the maximum at the center. With the full-support companions first, the center equation reads
$$
 Y_0=16X_0+\sum_{j=1}^a X_j .
$$
When choosing successive summands the remaining modulus cannot exceed the number still needed times $\sqrt M$. With $T=\sum_{j=0}^7|X_j|^2$, the norm equation requires
$$
 8(16-T)-\sum_{j=1}^a\Re(X_j\overline{X_0})
$$
to be a sum of contributions over the 21 companion pairs. For $X_j\overline{X_l}=u+iv$ the possibilities are $0,\pm u,\pm v$, by the scaled Gram entries. A bit set tracks all independent choices. The radius 200 suffices since the sum of the largest absolute contributions is at most $3T\le84$. Exactly 189 center and coefficient combinations reach the linear test below, and none pass.

### Six columns

Here $D=128$ and $N=16(1+\langle c,pc\rangle)$ lies from 12 to 24 for the retained first types. A stabilizer eigenbasis in the $p$ code lifts to a physical eigenbasis containing $p$, restricted to the hyperplane of labels with the center's sign on $p$. Adding the measured generator to the lifted generators proves coverage. The centers are eligible when
$$
  6|Y_0|^2\ge N(128-a\sqrt{128}).
$$
Thus $|Y_0|^2>128$ and $k\ge4$. We round $\sqrt{128}$ upwards to $11314/1000$ in necessary tests.

For the real center with data $o,U,Q,b$, a group element has flip $x=Ui$ and mask $z'$ such that
$$
 z'\cdot Ut=Q(t+i)+Q(t)+Q(i).
$$
Its eigenvalue sign exponent is $Q(i)+b\cdot i+z'\cdot o+|x\land z'|/2$. In particular $|x\land z'|$ is even. The sign changes with the evaluation of $i$ on the changes of $b$ and of $z'$ on the changes of $o$. The routine `Model` uses the dual of the completed basis to enumerate all 255 choices of nontrivial check. It evaluates the expectation directly from the 256 phases and independently checks the squared norm sum on the hyperplane. Reading hyperplane labels in increasing binary order is a linear parametrization, omitting the least significant bit present in the equation.

The `six` namespace in `centers.cpp` groups the remaining possible centers by $N,z,Y_0$ and the set of other Gaussian amplitudes modulo fourth roots. It enumerates the five nonzero Gaussian integers with $LT\le S$ up to unit and permutation within the two types. The first $a$ are then oriented with all possible phases, since one can choose unit phases on their columns to give scaled entry 1 at the origin. Write $b$ for the sum of these oriented coefficients. The coefficient on the central column must satisfy
$$
 Y_0-b=\pi^7 X_A\ne0.
$$
It suffices to check divisibility of the norm by $2^7$. If $p$ is diagonal, all six coefficient norms must also be even by the stronger isolation bound.

Each other coordinate is a sum of the $a$ full-support coefficients times Gaussian units and the remaining coefficients times zero or a unit times $\pi$. The checker enumerates this small alphabet. It also checks the exact norm equation. Before deleting the origin the squared norm of the five-term sum is $S+|b|^2$. It equals $128 T$ plus 16 times a sum of ten integers, one per pair. For a pair with coefficient product $X_i\overline{X_j}=r+is$, its integer belongs to $\{0,\pm(r+s),\pm(r-s)\}$. This follows from the off-diagonal entries being zero or $8(1+i)$ times a unit. The bit set `valid` computes the possible totals, retaining independent choices as a relaxation. All needed totals lie in the recorded range by the explicit bound on the sum of absolute contributions. Only complete Gaussian alphabet decisions are used to reject a coefficient tuple. Grouping by profiles saves repeated work and every surviving tuple is tested on its original coordinates.

Among eligible centers take one of largest coefficient modulus. This permits an extra rejection in `prefer_large`. Let $m$ be the largest squared coefficient among the five companions and suppose $m>|X_0|^2$. A term having that larger size could serve as center if $6m\cdot6313\ge11314N$, since for its own number $a'$ of nonorthogonal companions its squared entry is at least $m(\sqrt{128}-a')^2$. This contradicts the choice of center.

There is one more useful case. Suppose $N=16$, $m=4$, the proposed center has squared coefficient at most two and at most three coefficients have squared size above two. A size-four term as center has at most two other terms of that size. The modulus of its target entry would be at least
$$
 2\sqrt{128}-2\min(2,a')-\sqrt2\max(0,a'-2).
$$
For each $0\le a'\le5$ this is positive and six times its square exceeds $16(128-a'\sqrt{128})$. The code verifies the inequality with $11313/1000$ below $\sqrt{128}$ and $1415/1000$ above $\sqrt 2$. Again the larger term is eligible. This use of an alternative center is important even when the remaining linear constraints are consistent.

### The linear test for both sizes

For each off-center coordinate enumerate all phase choices giving the required entry with the proposed coefficients. For a full-support companion record the parity of the fourth-root exponent relative to its entry at zero. For an orthogonal companion record whether it is active. Each recorded bit is a linear function of the label. For the first type this uses the quadratic phase representation in Clifford coordinates, and for the second it is the equation of the affine hyperplane. Each set of possible bit patterns at $u$ is encoded by a mask $w[u]$, initialized to the singleton zero at the origin. Intersect $w[u+v]$ with the binary sum set of $w[u],w[v]$. Skipping expensive intersections merely weakens this test. Each activation bit and every difference of two of them must attain each value on at least $D/2$ labels. Both `Rule` implementations only delete patterns failing necessary conditions.

On six columns this covers 271,439 center cases with 26,048 profiles. Of 3,290,996 center and coefficient combinations, 399,317 require the linear test. All are excluded. It follows that the six survivors must share another signed check in some pair.

## Two commuting outcomes

Use $q$ for the retained outcome opposite such a check on the seven-bit $p$ code, representing it by either of two physical lifts. Let $H_{pq}=\Pi_q\Pi_p c$. This state has at most four surviving terms. We first determine when this is possible.

For each of the 16 canonical first outcomes the function `seconds` in `measurements.py` iterates through all commuting signed labels modulo multiplication by $p$, omitting the identity of the quotient. It checks the count $2(4^7-1)$ for every first outcome. We use block symmetries fixing $p$, adjacent interchanges of equal block types, pairs of local sign changes, and a conjugation adjusted to fix $p$. Taking only a subgroup is sufficient for coverage. Signed multiplication uses the phase in the Pauli formula above. The generators for each block are tabulated from their actual actions, and combining disjoint blocks multiplies the signs. This gives 2,902 ordered representatives. The targets are all nonzero. After decoding any additional fixed bits the remaining number of bits is four, five or six. For a minimum expansion the fixed factors occur on all its columns.

### Equivalences

For a vector $v$ with Gaussian integer entries, `expectations` computes $e_a=v^*P_a v$ by Walsh transforms, including $e_0=\|v\|^2$. Divide by their common integer divisor. The resulting signed data determine the ray because the Pauli matrices form an orthogonal matrix basis. `Match` in `transport.hpp` proposes permutations of the labels, including signs, allowing conjugation. `Map` checks bijectivity, checks the multiplication phase for every generator against every label, with the phase conjugated in the antiunitary case, and checks all signed expectations. A failed or truncated search makes no identification.

For clarity, these checks imply a genuine equivalence on vectors. Take the joint positive eigenray of the images of the coordinate $Z$ operators, then apply products of the images of the $X$ operators in binary order. These give orthogonal equal-length basis vectors with the required generator actions. Conjugate the input first if indicated. Preservation of the multiplication phases extends the action to all Paulis. This constructs a Clifford or antiunitary Clifford up to scale. `Transform` chooses the common scalar by mapping the source target to the destination exactly. When transporting a list of terms, the same scalar is used for every term. The code checks all divisions and the sums. Searches modulo automorphisms of a single target are expanded by closing the lists under the very maps used to identify cases.

## From pairs to weighted triples

A list of terms is **weighted** when the actual summands, including their coefficients, are specified. We allow permutation. All computed lists have one stated common scale, removed when reading them as expansions.

For a nonzero nonray on $n$ bits, `pairs` returns the complete list of two-term sums at scale 2. Choose a binary space of labels of dimension $n+1$ disjoint from the unsigned labels of target checks. This is possible since the latter have dimension at most $n-1$. The space meets every column group in a nonzero label. An outcome killing one term therefore leaves a ray. Lift it in all $4d+1$ ways, where $d$ is the half dimension, and test the residual in the other half by affine support and quadratic phase. The choice of space ensures that the outcome used cannot vanish. This proof also shows that a nonray without checks that has no ray outcome cannot have rank two.

### A necessary spectrum test

For speed the program first applies `two` and `Spectra` in `exact2.hpp` to many slices. We give their justification since a false negative would matter. For a signed outcome $sP$, unnormalized expectations on the commutant are proportional to
$$
 e_R+s\,\epsilon(R,P)e_{R+P},\qquad P_RP_P=\epsilon(R,P)P_{R+P}.
$$
`Probe` uses one representative per coset, eliminating the pivot and its paired symplectic coordinate. It first sets both to zero, then determines the paired coordinate by commutation, which leaves the other coordinates in symplectic order. When applying the construction recursively, `good` also adjusts generator-product phases. The program checks the pure-state squared norm identity.

Let $N$ denote the identity entry in this integer scale. Remove any additional fixed bits. For each such bit half the labels are zero by anticommutation and all remaining absolute values occur twice. Thus the histogram after compression follows by subtracting those zeros and dividing by the check group order. Call the compressed dimension $d$. A ray has values only $0,N$. At $d=2$ the three nonidentity values have squared sum $N^2$, by purity.

For $d\ge4$, two terms in a minimum pair for a target without checks have no common signed check. They have one of two forms, up to Clifford coordinates, phases and weights. This follows by putting the common unsigned part first, then choosing dual bases of the two transverse Lagrangians in the remaining symplectic quotient. Pauli translations set the remaining generator signs. Write $a,b$ for the squared term norms in the same scale.

* In the transverse case the rays can be taken as $|0\cdots0\rangle$ and the uniform ray. Let $f,g$ be the real and imaginary cross terms, twice the product of the scalar magnitudes divided by $\sqrt d$ with the relative phase. Then $N=a+b+f$ and $d(f^2+g^2)=4ab$. The nonidentity magnitudes are $|a+f|,|b+f|$ each $d-1$ times, and $|f|,|g|$ respectively $(d-1)(d/2-1),(d-1)d/2$ times. Indeed the last two counts distinguish $x\cdot z=0,1$ for nonzero $x,z$. Thus $f,g,a,b$ are integers in this scale. Also $|f|\le (a+b)/\sqrt d\le N$ when $f<0$, and $|f|\le N$ when $f\ge0$.
* Otherwise the rays are $|0\rangle|0\cdots0\rangle$ and $|1\rangle$ times the uniform ray on the remaining bits. Here $N=a+b$. The half commuting with the first $Z$ contains, besides the identity, $|a-b|$ once and $a,b$ each $d-2$ times, the rest zero. In the other half the two cross magnitudes occur $d^2/4$ times each and satisfy $d(f^2+g^2)=8ab$. These entries are again integral. The commuting half contains $2d-3+[a\ne b]$ nonzero entries including the identity. Before compression this count is multiplied by the number of decoded check products. The Walsh transform of the indicator of nonzero entries tests this count for a possible first $Z$.

All multiplicities add in case of coincidences. `Spectra` lists the possible magnitude sets using integer squares, allowing all relevant powers of two for $d$. The bit mask for set membership can merge sets, which only admits extra candidates. Any tested subset of entries must still fit a single set. The test on the full histogram uses the counts above. Large scales outside the small table are retained when using `Scorer`. These filters can only remove impossible pairs. The weighted lists themselves use the slice calculation.

### Three terms

For each reduced target the calculation finds no ray outcome. For small targets this is tested directly, and for the others the preceding filter also retains every ray. Thus in a three-term sum no two terms share a signed check, since the opposite outcome would have at most one term. There must be at least $3(2^n-1)$ distinct signed outcomes of rank at most two, opposite the checks of the three columns. `Study` counts them before any pruning. If needed, `Triples` selects both signs of the labels $1,\ldots,2^{n+1}-1$, a space meeting every column group away from zero. It takes all pairs for the selected half, all lifts of both terms, and a single ray for the residual in the other half. This gives the complete triples at scale 4. It tests for ray outcomes over the whole label space.

## Four terms with a shared signed check

Take a reduced target without checks or ray outcomes. Suppose two terms have check $-r$. Exactly two are killed and the two surviving slices form a minimum pair. Write $e$ for the dimension of the signed checks of this pair sum in the selected half. Both terms there carry the whole group.

Lift each nonidentity decoded check in the two ways differing by $r$. If both survivors are supported on the selected half, both lifts work for both columns. Otherwise compare their lift characters as in the elementary facts. We use only common lifts in the centralizer of $r$.

Each nonidentity shared lift gives another signed outcome $s$ opposite that check. The $r$ slice has sign $-s$, so the joint $(r,s)$ sector is empty. The $s$ slice must be a pair supplied by the two terms killed at $r$. Thus $s$ is one of the commuting partners recorded by `Study`. There are at least $2^{e-1}-1$ such partners when $e\ge1$, by the lift bound. Repeated deletion of rows with too few partners is safe. For every remaining pair of partner measurements `cross` chooses both weighted pairs, lifts each term with the required opposite sign of the other measurement, and compares the two pair sums with the target. An additive 64-bit index accelerates equality queries. The lists include every collision and equality is checked on the actual vectors.

If the two surviving terms have no common lift of a nonzero decoded check, then $e\le1$. For $e=1$ both opposite slices must be nonzero and the two lifts must use different characters. For $e=0$ there is no restriction. In `single` we loop over the two shifts and solve the residual as a pair. A zero residual makes the two missing terms proportional. A ray residual gives either a shorter sum or a split with at least $n-2$ shared checks on the full $n$ bits by the elementary split bound. The program flags this case. It cannot occur for a minimum quartet, and will only be omitted for a rank-three target where that many shared checks are already forbidden.

One shortcut in `single` checks possible residual amplitudes after a Clifford change of coordinates. Modulo fourth roots, a pair with respective nonzero entry classes $a,b$ has only the classes
$$
 a,\ b,\ a+b,\ a-b,\ a+ib,\ a-ib
$$
besides zero. From two distinct observed nonzero classes one can generate at most 21 alphabets covering all possibilities. Both can be single entries, one can be a single entry and one a sum in either order with four relative phases, or both are sums. In the last case write the two as $a+b$ and $a+i^j b$ with $j=1,2,3$ and allow all four phases on the second observation. Clearing the small denominators gives the test in `Alphabet`. The shortcut is necessary in every frame, including a sample of coordinates.

All full weighted quartets from these searches sum to eight times the target, as checked by `Book`. In particular we do not identify lists merely because their unsigned groups coincide.

## Four terms without a shared check

The tests in this section work directly on the four columns of a putative minimum expansion.

### A counting shortcut

On $n$ bits put $d=2^n$. If $k$ terms share no signed check in any pair, at least $k(2^j-1)$ distinct signed outcomes in **every** label subspace of dimension $n+j$ have rank at most $k-1$. Indeed the subspace meets each column group in dimension at least $j$. Count the outcomes opposite these checks, retaining the zero target as possible.

After killing one term of an unshared quartet, the three others survive. Each pair can now have at most one independent common signed check by the lift bound. In the corresponding subspace count on $n-1$ bits, subtract at most three pair coincidences. Thus at least $3(2^j-2)$ signed outcomes there pass the pair filter. `attempt` and `Scorer` use these inequalities on a chain of subspaces obtained by adjoining one binary generator at a time. Early termination only uses a failed lower bound or returns a possible case. Consequently failure rules out the original quartet.

### An exhaustive measurement-basis test

Here $n=5,6$. Write $v$ for the decoded integer target and $h=v/\pi^b$ for its actual scale up to a fourth root of unity. Recall $\pi=1+i$. In `Chart`, $b$ starts at 8 and increases by one at each split with a nonzero flip. This accounts for every omitted Hadamard normalization. The lattice already proved implies $\pi^{12}\langle s,h\rangle\in\mathbb Z[i]$ for every stabilizer bra, by reattaching the fixed bits. Put
$$
 N=2^{12-n}\|h\|^2,\qquad Y_u=\pi^{12}\langle A_u,h\rangle .
$$
Thus $\sum|Y_u|^2=dN$. The isolation lemma gives nonzero coefficients $X_j/\pi^{12-n}$ with $X_j\in\mathbb Z[i]$. No assumption of equal coefficient moduli is made.

Use the eigenbasis of a central column. Write $a$ for the number of its nonorthogonal companions, $z=3-a$. The same inverse Gram argument as for six columns gives a center such that
$$
 4F\ge N(d-a\sqrt d),\qquad F=|Y_0|^2.
$$
Before deletion the three companion columns scaled by $\pi^n$ have squared norms $d$ and off-diagonal moduli at most $\sqrt d$. Deleting the center costs $a$. Thus with $E=dN-F$, $L=d-2\sqrt d-a$, the companion coefficient norm sum $T$ satisfies
$$
 LT\le E,\qquad T\le\frac{(3d+a\sqrt d)N}{4L}.
$$
At a coordinate with $t$ active orthogonal companions, $L|Y_u|^2\le (a+2t)E$ off the center. For labels requiring all $z>0$ active, take the span of their differences, say of size $m$. The span must have only the $a$ other contributions, contain no required-active label, and allow at least $z$ distinct forms among $d/(2m)$ possible forms. If $a=0$, the common kernel forces at least $d/8-1$ zeros away from the origin. Use $5657/1000$ as an upper bound on $\sqrt{32}$ and the exact $8$ for $\sqrt{64}$, always relaxing the tests.

`codes` enumerates reduced binary row echelon bases of every direction of dimension $k$ and takes the nonpivot coordinates as a complement. `survey` runs through all phase parities and quadratic graphs. A Walsh transform on each coset supplies all linear signs. This enumerates $\prod_{j=1}^n(2^j+1)$ bases, with all possible origins. The entries before recentering are the unnormalized transform multiplied by $\pi^{12-b-k}$ up to a common unit. The norm tests on these entries can be performed by integer shifts since the scaled entries are Gaussian integers.

We again enumerate the companion $X_j$ up to units and ordering within each type. Choose all orientations for the $a$ full columns at the origin and write $B$ for their sum there. The central coefficient must have $Y_0-B$ nonzero and divisible by $\pi^n$. The allowed total squared norm of the three companion terms is $E+|B|^2$. It must be $dT$ plus a sum over pairs of zero or twice the real part of a unit times $\bar\pi^n X_j\overline{X_k}$. The allowed coordinate alphabet and the linearity tests are the three-column versions of the five-companion tests above.

Finally, `Phase` enumerates all distinct nonzero activation forms for the orthogonal columns, subject to the label masks. On an active hyperplane eliminate a pivot and use the remaining bits as affine coordinates. On each support the low exponent bit is affine and the high bit quadratic. For full columns the constants are zero because their phases at the origin were absorbed into the coefficients. For the other columns allow both constants. Indeed the carry bit of a sum of bits is the sum of their pairwise products modulo two.

Each coordinate has at most 64 possible tuples of the two exponent bits on each of the three columns. Keep all tuples with the exact sum. Inactive bits are recorded as zero. Binary elimination restricts each coordinate to the equations already known. Equations constant on a remaining set are found by taking the annihilator of its difference span. Repeat and, when needed, branch over every remaining tuple at one unresolved coordinate. An empty set or an inconsistent equation eliminates that choice. At a leaf the vectors are determined and their sum and ray conditions are checked. Test each pair for absence of a shared check by overlap or direct intersection. Inverting the transform gives the weighted quartet at scale 32. The program checks the sum again in the original coordinates.

### Outcome census

Of 2,902 ordered representatives, 68 can be sums of at most four terms. They account for 1,178 individual signed second outcomes spread over the 16 first representatives. In our run 975 additional representatives required separate rejection tests. Of these, 955 were excluded with the counting shortcut after the pair and shared-quartet tests, and 20 by an exhaustive measurement-basis search. These last counts can depend on which isometries are found. Every failed identification requires a fresh test.

There are 14 retained seeds, the 14 coordinate choices in `examples` in `measurements.py`. The identifiers are just indices. Seed 1 has rank three with 16 weighted triples after compression. The others have rank four. No unshared quartet is found on the reduced bits for any of the latter. The complete catalogs for the 13 rank-four seeds contain 183,118 weighted quartets.

Restore the extra fixed bit where present and count signed pair intersections on all six bits. Every quartet has some pair of intersection dimension at least one. Only seed 108 allows maximum one. Rows with maximum at most two occur only at seeds 4 and 34 on five free bits and 22, 32, 76 and 108 on six. All of these facts are tested by `catalogs`.

### Returning to six terms

Call a signed second outcome *available* if it belongs to a retained orbit. A check shared by two terms of $F_p$ must have an available opposite. No four terms in $F_p$ can share a check, since every available outcome has rank at least three. In particular at a rank-four outcome exactly two terms are killed.

Suppose two terms of $F_p$ share two independent checks, a situation we call a plane. Let their opposite outcomes be $q,r$. Then $s=-qr$ is available too and kills those same terms. Among the 174 plane representatives computed under symmetries fixing $p$, 155 have at least two rank-four outcomes. Of the 155, exactly 22 have a rank-three outcome as well. The other 19 planes have three rank-three outcomes. The signed representatives in `classify` are modulo multiplication by the first check, and `Action` checks the transport on actual physical strings and on vectors in the first code.

Order a plane with rank-four outcomes $q,r$ first. In the simultaneous sign coordinates $(++,+-,-+,--)$ for $q,r$, only the last sector can contain the two killed terms. Each of the four other terms must supply a nonzero column to each of the $q$ and $r$ lists. Thus their first three sectors can be read from two weighted quartets, with matching first sectors. If $s$ also has rank four, the two middle sectors together must match its weighted quartet too.

`Channel` takes the catalog through the verified change of coordinates, restores any extra fixed bit and embeds in the seven-bit $p$ code. Each quartet then sums to $32\Pi_q F_p$ in the common integer representation of $F_p$. `Action` transports to the rest of the physical orbit and checks the signed labels and the target. `Slice` aligns the two measured bits by successive splits. If the second label has opposite signs on the halves, the two decoders differ by a conditional Pauli correction, still Clifford. The matching enumerates all permutations consistent with the shared sector, including repeated zeros. All comparisons use actual weighted vectors.

Here is how `Restore` finds the fourth sector of each surviving column. Its nonempty sectors form an affine set of bit pairs, since projection of an affine support is affine. The slices on them are phased Pauli translates of each other.

* If just one of the first three is nonzero it must be the first. The last can be zero or any phased translate.
* If two are nonzero the last must vanish. Test for the translation between the two.
* If all three are nonzero, find a phased Pauli taking the first to the second. Its action on the third gives the fourth up to sign. Indeed, a stabilizer generator translating by the corresponding bit pair acts on the remaining qubits by a fixed Pauli with only a sign depending on the starting sector. Any other choice agreeing on the first differs by a stabilizer of the first, which has definite sign on its Pauli translates.

Subtract the four choices from the required fourth sector and solve the remainder as an exact weighted pair. A zero or ray remainder contradicts minimality of the six. As a shortcut `possible_pair` checks a subspace of six binary label dimensions on these five bits. It must meet a term group, so some outcome there must be zero or a ray. Equal nonzero entry magnitudes and support size a power of two are necessary before doing the full ray test. The complete check restores all six terms, verifies every ray and checks the sum at scale 256.

There are 92,508 candidate sums counting the matches as encountered. All but 182 have first type 20. The other 182 have type 201. Two tests eliminate these candidates in the following order.

1. If three terms in $F_p$ share three independent checks, at least one lifts in common to the eight original columns. This is impossible by the first-measurement bound. This eliminates 1,760 candidates including all 182 at type 201.
2. Suppose two terms share a signed group of dimension $h\ge2$. With the section acting identically on the two halves, the lift characters agree at least on a hyperplane. Every nonzero element of that hyperplane must have a common lift with an admissible opposite first outcome. The function `permits_pair` tries every hyperplane and every linear character on it, extending characters to the whole space modulo the functional defining the hyperplane. This also covers agreement on the entire space. Allowing just the first types
   $$
       20,\quad 40,\quad 110,\quad 200,\quad 201
   $$
   excludes the remaining 90,748 candidates at type 20.

To justify the order of the second test, the rank-three seed occurs only at first types 20, 110, 200 and 201. At every first type outside the displayed set the first test alone rules out planes. The next argument excludes those types without using test 2. Thus test 2 at type 20 has no circular dependency.

### Rank-four outcomes without a plane

The following argument applies for fixed $p$ when planes and shared checks with rank-three opposite are both excluded. Every remaining quartet must have maximum signed pair intersection at most two, since three independent checks shared by a pair would lift to a plane. We use this first on types without a rank-three outcome and later on the remaining types once the local case is settled.

First handle seeds 4 and 34. They have one extra check. In $F_p$ split into two bits using the measured $q$ and the opposite $r$ of a lift of this extra check. The $(++)$ sector vanishes on every term. It vanishes on each surviving term by minimality of the quartet and on each killed term by definition. Each original term thus occupies at most two of the other three sectors, by affinity. The three outcomes $q,r,qr$ cut out those sectors individually on this support. Each sector needs at least four terms. Indeed if it has at most three, the corresponding measurement kills at least three and its available outcome would have rank three. So each has four, each term occurs twice, and exactly two terms join each pair of sectors.

`arms::run` checks the three induced quartet lists. The extra fixed label adds one to all intersection dimensions, so on the five remaining bits the maximum must be at most one. For each column record the unsigned group and one nonzero entry modulo fourth roots. Both are unchanged between the two sectors containing that term. A quartet must therefore split into two pairs of these keys, one present in each of the other lists. Repeatedly remove rows with no such split. All lists become empty in the 14 representative cases.

The six-bit cases that are left use the four seed numbers listed above. For each $p$ keep all such second outcomes provisionally live. For a quartet, each of its four columns must choose a single lift character on the span of all checks it shares with the other columns. `Candidates` enumerates all such characters. Agreement of two characters on a check forces a shared check in $F_p$. Two agreements for the same pair would give a plane. A repeated lifted check on different pairs would force a rank-three opposite or worse. Every agreement must have an opposite in a live orbit. `Coarse` uses the pair test first, allowing extra possibilities in this preliminary pass, then enforces the simultaneous conditions. Remove an orbit when no quartet works. This eliminates six of the seven initial orbits, leaving only seed 108 at first type 40. The iteration is separate for each $p$.

### The remaining four-block outcome

Here the first outcome is the even parity of the four $a$ bits and the second is the even parity of the four $b$ bits, with $(a_i,b_i)$ the physical blocks. The latter is the only second orbit still possible at this first outcome. We have already excluded every plane in the seven-bit code, that is, two terms sharing two independent signed checks. Write $q$ for the second check. On seven bits use the raw unnormalized target
$$
 F(a,b)=i^{\sum_{j=1}^4 a_j b_j},\qquad
 a_1=a_2\oplus a_3\oplus a_4 .
$$
Let $B$ be the horizontal vector flipping all four $b$ bits. Split each of the six terms into its two $q$ sectors. Two terms $K_1,K_2$ lie entirely in the minus sector. The other four have nonzero plus sectors forming one of the 387 weighted quartets.

Call a signed check shared by two columns of the quartet *forbidden on lifting* when neither of the two opposite outcomes on the seven bits belongs to the remaining orbit. A check of a nonzero projected term has at least one signed lift fixing its parent term. Both projected columns therefore have nonzero minus sectors, since if one were zero that term would carry both lifts. In fact their two parents carry distinct lifts. Also neither $K_i$ can carry the underlying unsigned label of either lift. Indeed these two lifts differ by multiplication by $q$, so exactly one would have the right sign on $K_i$, giving a forbidden shared check.

The routine `exceptional` checks the following facts on the actual weighted quartets, with the factor 32 removed.

* Squared norms are 16 or 32, and all amplitudes are Gaussian integers. Every column of norm squared 16 belongs to a pair with a check forbidden on lifting. There are 384 rows with one such column and three with four.
* Every row has some such forbidden check whose lift is diagonal and whose phase mask annihilates $B$.

Consequently each of the four parent terms is a Gaussian integer multiple, divisible by $\pi^5$, of a normalized stabilizer in our Gaussian gauge. Indeed a nonzero second sector doubles the squared norm and is a phased Pauli translate of the first. The parent amplitude on its support is Gaussian integral. Multiplying it by $\pi^d$ for support size $2^d$ gives a coefficient of norm squared 32 or 64.

We construct a full-support stabilizer bra killing both $K_i$. Write $U_i$ for the projection of the unsigned group of $K_i$ to the seven flip bits. Its vertical subgroup has masks $U_i^\perp$. The second finite fact implies $U_i$ is not contained in the line generated by $B$. The two unsigned groups intersect in dimension at most two, since agreement of signs has codimension at most one, and two shared signed checks are excluded. Hence $\dim(U_1+U_2)\ge5$ by looking at the common vertical subgroup. Modulo $B$ their images are nonzero and span dimension at least four.

Choose one label from each group, commuting with each other and with flip parts independent modulo $B$. If one projected image modulo $B$ has dimension at least three, first choose a label from the other with nonzero image. The commutation condition costs at most one dimension, leaving a choice outside the line of the first. Otherwise both images have dimension two and are disjoint, and the same choice works. Extend the two labels to a graph $(x,Tx)$ with $T$ symmetric and $B^T T B=0$. In a basis starting with the two flip parts and $B$, the two prescribed columns of the bilinear form agree on their cross entry by commutation, and the third diagonal entry is free. Choose eigenvalues killing the two terms. The bra has a full-support phase $i^{g}$ with
$$
 g=\ell\cdot x+2Q(x)\pmod4,\qquad
 \sum_j\ell_{b_j}=0\pmod2.
$$
Indeed the parity of the phase change on a flip $x$ is $x^T T x$. Here $Q$ is binary quadratic.

Remove the common denominator of this bra. Its value on the four surviving terms is divisible by $\pi^5$, using the integral scaled stabilizer overlaps on seven bits. Its value on $F$ has valuation exactly four. To see the latter, work with squarefree binary monomials in the seven free bits. Each factor $1+(i-1)a_j b_j$ costs at least one power of $\pi$ for degree two. In the first factor the integer polynomial for the parity $a_1$ has coefficients divisible by $2^{d-1}$ in degree $d$, so using a nonlinear piece cannot reach degree seven at cost four. In the bra each degree costs at least one power of $\pi$. Summation supplies a factor 2 per missing variable. Thus modulo $\pi^5$ only the top monomial matters, and only two kinds of contributions can reach degree seven.

* Selecting all four target factors gives $(i-1)^4$ times an odd coefficient, since on $a_2a_3a_4=1$ the parity is one.
* Selecting three target factors requires the missing $b_j$ from the bra. Each triple of $a$ forms is independent over the binary field, so the top coefficient of their product is odd. The resulting total divided by $\pi^4$ reduces to $\sum_j\ell_{b_j}=0$ modulo $\pi$.

This contradiction eliminates the last four-block case.

## Rank-three outcomes on the active blocks

It remains to justify the exclusion of shared checks with rank-three opposite and of planes with only such outcomes. These can occur only at the four first types 20, 110, 200, 201. Their first check acts on the first two blocks. Write $A$ for the three decoded bits there, and $B$ for the other four bits. We have
$$
 F_p=v_p\otimes f^{\otimes 2}
$$
up to a common scalar. Call a label local when it acts on $A$ alone. The code checks that the available local outcomes are exactly those with seed 1, and all seed-1 outcomes are local. At the four types, in order, the counts are 42, 5, 2 and 14. For each such $q$, the active state $\Pi_q v_p$ is a nonzero stabilizer ray. Write $M_q$ for its three-dimensional signed check group including $q$. Every plane now possible is entirely local since otherwise a member would have a rank-four opposite.

### Rigidity of the extra fixed factors

We claim that every term surviving $q$ carries all the checks of $M_q$ after projection. This is automatic for three survivors by minimality. Consider four survivors. In the six-bit $q$ code no pair can share four independent checks. They would lift to at least three in $F_p$, commuting with and independent of $q$. Those cannot all be local since adding $q$ would exceed the local isotropic dimension three. This would give a plane with a nonlocal member.

Here are the finite facts about $f^{\otimes 2}$ used in the proof. The routine `triple_facts` builds all 16 weighted triples using `Triples`. Normalize squared norms relative to the target. Each triple has two terms of mass $1/2$ and one of mass $1/4$. The 48 terms have distinct rays. The 32 heavier rays have distinct unsigned groups, and the 16 lighter rays share a further group. For two distinct terms, if their difference is a stabilizer term, they come from different triples, have equal mass, and their difference has mass $1/2$. This last assertion is tested on all unordered pairs, with 360 ray differences. The facts persist on tensoring with a fixed local stabilizer, under a common nonzero rescaling and under a Clifford change of coordinates.

Choose any one of the remaining local checks of the product and split at it. Write the four terms as $(a_i,b_i')$ with sum $(h,0)$, so $h$ has rank three. Denote by $W$ the 48 weighted terms for $h$, with masses relative to $\|h\|^2$. The preceding facts apply since any other fixed factor of $h$ occurs in all minimum triples. No two nonzero $b_i'$ are proportional. Otherwise their five common checks would lift to at least four in the $q$ slice.

Suppose some $b_i'$ is nonzero. Their sum vanishes, so at least three are nonzero. Also at most one $a_i$ vanishes. Choose any $i$ with both slices nonzero and a phased Pauli $R$ taking $b_i'$ to $a_i$. For every signed stabilizer $g$ of $a_i$, contract by the map
$$
 (a,b)\longmapsto a-gRb .
$$
This is a controlled Pauli followed by a one-bit stabilizer bra. It leaves $h$ unchanged on the sum and annihilates term $i$. The other three outputs must therefore form a minimum triple in $W$.

For any $j\ne i$ with $b_j'\ne0$, some $g$ changes $Rb_j'$, since this vector is not proportional to $a_i$. Its change is a nonzero stabilizer term by Pauli projection. If any $b_k'=0$, one output of the triple would stay fixed, uniquely identifying the triple, whereas changing another by a stabilizer term requires different triples. Thus all $b_j'$ are nonzero.

If $a_j=0$, the three other $a_i$ themselves form a triple. The unsigned group of $b_j'$ cannot equal that of any $b_i'$ with $i\ne j$, since then some $g$ changes the sign of $Rb_j'$ and gives opposite outputs in $W$. For distinct groups one can choose $g$ outside the unsigned group of $Rb_j'$, so its image is orthogonal. The difference rule gives $2\|b_j'\|^2/\|h\|^2=1/2$. But then $-Rb_j'$ is light, with the same unsigned group as the light member of the triple of $a_i$. That member has the unsigned group of its corresponding $b_i'$, a contradiction.

All eight slices are now nonzero. If two $b_i',b_j'$ have the same unsigned group, some $g$ reverses the sign of $Rb_j'$. The difference rule gives mass $1/8$ for $b_j'$. There must be a third term with different unsigned group, since nonproportional rays in one such group are orthogonal and cannot sum to zero. Using that term as the pivot gives mass $1/4$ for $b_j'$ by orthogonality instead. Thus the groups are all different, and the same orthogonality argument gives mass $1/4$ to every $b_j'$ and hence to every $a_j$.

Finally $a_j$ and $gRb_j'$ are phased Pauli translates of each other. They are either orthogonal or proportional with a fourth-root ratio. The resulting difference has mass $0,1/2$ or $1$, never $1/4$. This contradicts the light member required in every triple. The unwanted slices therefore all vanish. Applying the argument to each extra local generator proves the assertion.

### Incidence on the three local bits

Enumerate the possible groups of local checks of one term of $F_p$, including the trivial group. The counts by dimension are $1,126,1260,1080$. The enumeration adjoins commuting independent signed labels in increasing order of the least unsigned label in the new coset. The same subgroup cannot be missed since its smallest unused label is always a choice. For a shared local check $-q$ the opposite must be available. Each group must either contain $-q$, or supply the local checks of $M_q$ after projection. Thus if it already contains $q$ it must contain $M_q$, and otherwise its intersection with $M_q$ must have dimension at least two by lifting. Impose these requirements simultaneously for every shared local check.

`incidence` takes one distinguished shared check from the representative outcomes, chooses two or three columns carrying it and the rest surviving, and enumerates multisets in each part. A fourth occurrence of any check is impossible. Three columns may not have three independent checks in common by lifting to the original expansion. The 156,250 remaining assignments all have exactly four shared local checks, each on three terms. The six terms carry the six distinct two-element subsets of these four checks.

Consequently the four labels commute pairwise. Their four opposite projections are minimum triples. Each column appears in two triples, and any two triples have exactly one common column. Its $B$ ray has the same unsigned group in the two appearances. Indeed the column already carries two independent commuting local labels. If one of its surviving projections acts trivially, the column is already a product, which suffices. Otherwise the two projecting labels agree modulo the two fixed labels up to sign, since all four lie in an isotropic space of dimension at most three. The two slices then either agree or are Pauli translates on $B$.

A heavy unsigned group determines the other heavy term in its triple, including the signed group. Follow a heavy term from one triple to the other in which its column occurs. The partner heavy term repeats on two **different** columns, since only one column occurs in both triples. Each of these two columns before projection has at least a three-dimensional subgroup of those four checks acting on $B$ alone, by taking the kernel of the lift character. Those subgroups intersect in dimension at least two, a forbidden nonlocal plane.

This excludes all shared checks with rank-three opposite. Thus all planes have been excluded. The no-plane argument now applies to every first type. It precludes the second shared check forced by the six-column argument, contradicting the original expansion. The established lower bound and the nine-term witness give $\chi(f^{\otimes4})=9$.

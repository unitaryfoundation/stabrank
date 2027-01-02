# The exact stabilizer rank of the nine-qubit magic cat

**Claim.** Every complex stabilizer expansion of the challenge state
$$
 c=\frac{t^{\otimes 9}+u^{\otimes 9}}{\sqrt 2}
  =\frac1{16}\sum_{|x|\ {\rm even}} i^{|x|/2}|x\rangle,\qquad
 t=(|0\rangle+e^{i\pi/4}|1\rangle)/\sqrt2,\quad u=Zt,
$$
has at least nine terms. The existing `bounds/cat-m9-upper-9.json` supplies the other inequality.

The difficulty with eight terms is that a large part of a putative expansion can disappear under projection. We use this twice. A measurement basis at one of the proposed terms first forces a shared Pauli check, and forces another on the six survivors. We then work in the other direction. A list of four terms on one outcome can come from very few compatible lists on the other outcomes. Retaining the coefficients in these lists is crucial.

Run `python verify_challenge/cert_cat_m9_rank9.py` from the repository root with the challenge dependencies and a C++20 compiler supporting 128-bit integers. The script works in a fresh temporary directory. It checks all 512 coordinates, regenerates the seven-site base case, and reconstructs every finite list used below. The 23 seed pairs in `enumerate_cases.py` merely choose coordinates for expensive cases. No rank, equivalence, or list of surviving terms is accepted on input.

The Bell argument follows the approach of Jonas Helsen and Xo1otl. The weighted lists and commuting measurements adapt the ten-site method of Dev D. Goyal, whose in-tree integer operations in `research/cat_m10_rank9/{ket,exact2,four}.hpp` are used here. The nine-site measurement-basis bounds, the coefficient isolation and phase tests, and the final compatibility arguments are given below. All references to code are to files in this repository.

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

## Seven sites and the first measurement

The runner calls `verify_base` from `cert_cat_m8_pauli.py` to reprove $\chi(\mathrm{cat}_7)\ge6$. Here are the details of the reduction so that this input can be checked independently. Decode parity by appending the parity of the six free bits. This gives the ray with entries $i^{\lceil |y|/2\rceil}$. If a signed check fixes a term of a sum of length $k$, the opposite projection costs at most $k-1$ terms. Keep all checks passing this necessary test, recursively at lengths five, four and three. The two-term test can select a check distinguishing the two rays. One slice is a single ray, and subtracting one of its possible lifts leaves a ray on the other side. Zero slices and rays are handled separately. At each higher level extend commuting signed groups by independent labels, testing every new product. Sorting generators by pivot and taking a least coset representative enumerates all groups. If an intermediate enumeration reaches its cap it retains the possibility.

The Clifford $J=(X+Y)/\sqrt2$ fixes $t$, negates $u$, interchanges $X,Y$, and negates $Z$ by conjugation. Site permutations and even sets of $J$ therefore fix the cat. The seven-site calculation verifies the 12 first orbits, covers all 2,046 signed second choices per first representative and groups their projectors by changes of generator, parity, permutations and even twists. Of 236 types, 101 pass the three-term tests. Seven first types remain, comprising 1,666 signed labels and 1,088 candidate rays. In the span tests scale each column to fourth roots and zeros. A nonzero independent minor on $r\le5$ columns has squared modulus at most $r^r\le3125$. It stays nonzero under $i\mapsto256$ modulo 65537, since vanishing would make its integer norm divisible by 65537. Thus a shortest complex span would give a span in the finite field by Cramer's rule. The last test covers all 214,060,736 unordered triples in 4,831 orbits. Modulo three chosen independent columns, the two additional columns must span the target. Equivalently, on also quotienting by the target, proportional residuals with different target coefficients suffice, with lower-length dependencies tested separately. The test finds no span. This reproduces the bound of Farrokh Labib using the in-tree seven-site calculation. Either sign between the two product endpoints has the same rank, by $J$ on one site.

Take a shortest expansion of $c$ of length $K\le8$. All columns have check $D=Z^{\otimes9}$. Work modulo $D$, on eight logical bits. Every nonidentity logical Pauli $p$ has two different physical letters $A,B$, since a constant equatorial word does not commute with $D$. Write $d=(|01\rangle-|10\rangle)/\sqrt2$ and $b=(A\otimes B)d$. The bra of $b$ annihilates the translated product on those sites for both endpoints. On $tt$ it has nonzero amplitude, since $At$ and $Bt$ are independent. On $uu$ the factor changes only by the $ZZ$ sign of $b$. Thus contracting $\Pi_p c$ with this bra gives a nonzero multiple of a seven-site sign cat. In particular
$$
 \chi(\Pi_p c)\ge6.
$$
No three terms can share a signed check. If two share $-p$, then $K=8$ and the six survivors give a minimum expansion of $F_p=\Pi_p c$.

Two restrictions will narrow the first choices.

1. No two columns carry the same positive equatorial pair $Q$. By twists we may take $Q=XX$ and allow either sign cat. Write $Q'=YY$. The joint $(-,-)$ ray is the singlet, dark on both endpoints. The $(-,+)$ ray is bright on both, since its probability on $tt$ is $(1-1/2+1/2-0)/4=1/4$ and it has definite parity. Contract with this ray. If two columns have $+Q$, all six others must survive. Suppose the unsigned group $L$ of a survivor contains neither $Q'$ nor $QQ'$. Then a check $R$ of it commutes with $Q$ and anticommutes with $Q'$, since $(L\cap Q^\perp)^\perp=L+\langle Q\rangle$. Inserting $\Pi_{-R}$ before contraction still kills the first two and now kills this survivor. It only halves the contracted target, because $R$ takes the bright bra to the dark one. This is impossible. Each survivor must therefore carry $+Q'$ or $-QQ'$ with the displayed signs forced by survival. These checks can cover at most four columns.
2. Neither sign of a two-site $ZZ$ can be shared. Read parity on the pair as one bit and its first site as the other. The even and odd sectors have local factors proportional to $(1,i)$ and $(1,1)$, respectively, times seven-site sign cats. In the sector killing the two proposed columns, the six survivors form a minimum sum, so each has that local ray. In the other sector their possible nonzero lifts have the same unsigned local label, by the slice rule. Contract this other sector with each of the two eigenbras of that label. Both contractions are bright because its own local label is different. They require at least twelve contributions in total. The six survivors contribute at most one each and the two killed columns at most two each, giving at most ten.

## A shared check at nine sites

In the rest of this section work on the even-parity sector of nine sites. This is a space of dimension $D=256$, with eight logical qubits. Use unit representatives and the normalized positive cat $c$. Assume a minimum expansion with $K\le8$ columns. We show that two columns must have a common signed check independent of physical parity.

### A large coefficient in a measurement basis

Suppose no pair shares a check. Two distinct columns have inner product zero or of modulus $1/16$, by the stabilizer projector formula. For column $A_i$ write $z_i$ for the number of the other columns orthogonal to it. Its squared fidelity in units of $1/256$ is $F_i=256|\langle A_i,c\rangle|^2$. The Gram matrix satisfies
$$
 G \succeq \operatorname{diag}((17-K+z_i)/16)\succeq\operatorname{diag}((9+z_i)/16).
$$
Indeed, charge an off-diagonal entry of modulus $1/16$ to its two incident diagonal entries using twice the product bound. Writing $c=\sum_i x_i A_i$, the vector of overlaps is $Gx$ and $x^*Gx=1$. The inverse inequality gives
$$
 16\le \sum_i F_i/(9+z_i).
$$
Choose a column $A$ for which $F/(9+z)$ is maximal. Then $F\ge16(9+z)/K\ge18+2z$. In particular $F=20$ would require $K=8$.

Use the simultaneous Pauli eigenbasis of the unsigned group of $A$, with origin $A$. Its labels $u$ belong to the eight-dimensional binary vector space of sign characters. The basis can be given Clifford phases. In this basis a nonorthogonal companion has modulus $1/16$ everywhere. An orthogonal one has modulus $\sqrt2/16$ precisely on a hyperplane $\ell(u)=1$ for some nonzero linear functional $\ell$, and is zero elsewhere. Indeed the unsigned intersection with $A$ is trivial in the first case and one-dimensional with opposite signs in the second. The stabilizer projector formula applies to each eigenray. Ratios between nonzero entries of a given companion are fourth roots of unity in Clifford phases.

Delete the origin and multiply the coordinates by $16$. Let $y$ denote the resulting target, let $M$ have the resulting companion columns, and write $v$ for their coefficients. Put $a=7-z$. Then
$$
 Mv=y,\qquad \|y\|^2=256-F,\qquad
 M^*M\succeq (160-a)I.
$$
Before deletion the Gram bound on seven columns is $256(1-6/16)$. The row deleted has squared norm at most $a$. All bounds using seven companions allow fewer by putting zeros at unused nonorthogonal positions in coefficient estimates. In particular, if $b$ is the largest squared modulus of an entry of $y$, then
$$
 b(153+z)\le (7+z)(256-F). \tag{1}
$$

### Finite measurement bases

The routine `centers` checks the following finite assertion. Under $F\ge18+2z$ and (1), the only possible pairs $(F,b)$ are
$$
 (985/16,169/16),\qquad (29,29/2),\qquad (20,10).
$$
For each it also checks the coordinate facts used below. No numerical threshold is used.

Here are details of the coverage. If a column has affine support of dimension $k$, then $F\le 2^k$ by the constant modulus of the cat on even strings. Thus $5\le k\le8$. Write $U$ for the linear direction of that support and $E$ for the even subspace in nine coordinates. The dot product on $E$ is nondegenerate because nine is odd. Specify $U$ by a basis of its annihilator in $E$, of size $8-k$. The checker enumerates sorted column multisets of its binary generator matrix, requiring even rows and full row rank. Permuting sites and applying invertible binary row operations do not change the case. Elementary row additions and sorting generate the identifications used. For $k=7$ one can take $U$ even separately on two blocks of sizes $s$ and $9-s$, $1\le s\le4$. Use the last site of each block as pivot for parity. At $k=8$ use just one block.

The phase in linear parameters $t$ is $i^{d\cdot t}(-1)^{q(t)}$, with $q$ quadratic over the binary field. Twisting the sites of any $u\in E$ fixes the target and translates the affine support by $u$. Its effect on the phase parity is to add to $d$ the functional $v\mapsto u\cdot v$ on $U$. These functionals exhaust the dual of $U$. Thus one can make the phase real, still allowing every affine coset and every linear sign. In a block with a parity pivot we may permute the nonpivot sites. The checker generates the quadratic graphs by adding a vertex with every possible incident set, then identifying graphs by permutations within the allowed blocks. Removing the added vertex justifies this inductively. There is no need to identify every equivalence.

The rows of a measurement basis are all support cosets and all linear signs, with the same quadratic part. Choose a linear complement of $U$ in $E$ for the coset coordinates. These are Clifford phases by the binary coordinate change, diagonal quadratic signs and the Walsh transform. For an integer Gaussian transform entry $h$ the scaled squared amplitude is $|h|^2/2^k$. Recenter the labels by binary translation. The enumeration retains every sign and coset passing the two inequalities.

### The case $F=985/16$

For $F=985/16$ there are nine peak labels of squared modulus $b=169/16$. They span the label space and sum to zero. A sum of any two different peak labels has squared modulus $29/16$. All 255 entries are nonzero.

If $z=0$, (1) fails. Each orthogonal companion misses at least one peak, by the zero sum of all nine labels. At a peak missed by the largest of the $z$ orthogonal coefficients, the triangle and Cauchy inequalities give
$$
 b\le \left(7-z+\frac{2(z-1)^2}{z}\right)\frac{256-F}{153+z}.
$$
Here the omitted square is at least the mean square within the orthogonal class, after which we apply Cauchy separately to the two classes. This fails for $1\le z\le5$. If $z=7$, the intersection of seven homogeneous kernels contains a nonzero label where the target would vanish.

For $z=6$ each peak misses at most one orthogonal companion. In detail the pre-deletion bound, applied to the vector $r$ of coefficient moduli, gives
$$
 256-F\ge 271\|r\|^2-16(\mathbf1^T r)^2.
$$
The single deleted nonzero entry costs at most $\|r\|^2$. If two orthogonal companions were missing, the bound for a peak using the inverse of $271I-16\mathbf1\mathbf1^T$ would be
$$
 b\le \frac{256-F}{271}
 \left(9+\frac{16}{159}(1+4\sqrt2)^2\right)<169/16.
$$
This is impossible, even replacing $\sqrt2$ by $3/2$. There are at most seven activation patterns with at most one missing among six. Two of nine peak labels have the same pattern. At their sum only the nonorthogonal companion contributes. Its squared coefficient would be $29/16$, greater than the bound $(256-F)/159$ on the whole squared coefficient norm.

### The case $F=29$

For $F=29$ we have $z\le5$ and (1) forces $z\ge3$. At every peak all orthogonal companions are active. Otherwise the factor $7+z$ in (1) drops to $5+z$, and the bound fails for all three possible $z$. The checker finds two peak labels whose sum has squared modulus $29/4$. At the sum all orthogonal companions vanish. The other $7-z\le4$ give at most $4(256-29)/156<29/4$.

### The case $F=20$

For $F=20$ the selected column has $z\le1$. If $z=1$, the maximal ratio is exactly 2. Equality holds throughout the diagonal Gram bound and every column has that ratio. The preceding exclusions and the enumeration force $F_i=20$, $z_i=1$ throughout. All nonorthogonal edges then have $x_i$ and $x_j$ of equal modulus and phases in fourth-root ratio, taking the normalized columns with Gaussian-rational phases. More explicitly, normalize an affine direction of dimension $k$ by $(1+i)^{-k}$, giving a unit Gaussian-rational ket. A nonzero inner product of modulus $1/16$ then lies in $\{1,-1,i,-i\}/16$, by the Gaussian sum formula (or unique factorization over 2). Equality in each edge charge gives the claimed ratio. The graph obtained by removing a matching from the complete graph on eight vertices is connected. Also $\langle A,c\rangle=10x_A/16$ by equality. Thus for every noncentral basis label $u$,
$$
 10\langle A_u,c\rangle/\langle A,c\rangle
$$
is a Gaussian integer. Indeed each $16\langle A_u,A_j\rangle$ is zero, a Gaussian unit, or a unit times $1+i$, in the same normalization. The checker finds a coordinate of squared scaled modulus $1/2$. The squared modulus of the displayed ratio there is $100/(2\cdot20)$, which is not an integer.

It remains to exclude $z=0$. Every entry of $M$ is then a fourth root of unity after column rephasing. Use a peak of $y$ of squared modulus 10 and rephase all columns to be 1 there. Divide $y$ and $v$ by this peak, obtaining $y'$ and $v'$ with $\sum v'_j=1$ and $\|y'\|^2=236/10$. Every row sum of $M$ belongs to the set $L$ of sums of seven Gaussian units. The checker calculates exactly
$$
 \sum_{u\ne0}\min_{s\in L}|7y'_u-s|^2=891/5.
$$
Let $\lambda,\Lambda$ be the least and greatest eigenvalues of $M^*M$. Its diagonal is 255 and its off-diagonals have modulus at most 17, giving $\lambda\ge153$, $\Lambda\le357$. The sum of squared deviations of the eigenvalues from 255 is at most $42\cdot17^2$. Thus if $\lambda\le155$, then $\Lambda\le302$. But
$$
 891/5\le\|M(7v'-\mathbf1)\|^2
 \le49\Lambda\left(\frac{236}{10\lambda}-\frac17\right).
$$
Both choices of bounds $(153,302)$ and $(155,357)$ make the right-hand side strictly less than $891/5$. This finishes the proof of a shared signed check.

## Isolating a coefficient with a stabilizer bra

Here is a second device for small expansions with no shared signed checks. Use logical Pauli labels in a symplectic binary space. Write $L_i$ for the unsigned Lagrangian of column $i$. Suppose the columns have no common signed nonidentity check in any pair. Then $\dim(L_i\cap L_j)\le1$ for $i\ne j$, and no nonzero vector belongs to three groups. These facts follow by comparing the two possible signs and taking the kernel of the relative sign character.

**Isolation lemma.** For six such columns on seven qubits, each chosen column $A$ admits a stabilizer bra killing the other five and having overlap of modulus $2^{-7/2}$ with $A$. For four columns on $n\ge5$ qubits the same statement holds with modulus $2^{-n/2}$.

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

### A Gaussian lattice for the nine-site target

Use $\pi=1+i$ and unit stabilizer representatives with denominator $\pi^k$ on affine support of dimension $k$. Nonzero overlaps on $n$ logical qubits with unsigned intersection of dimension $h$ are Gaussian units times $\pi^{h-n}$ by their modulus and unique factorization over 2. For every stabilizer $s$ in the even sector,
$$
 \pi^{12}\langle s,c\rangle\in\mathbb Z[i].
$$

Indeed the overlap numerator after removing the denominators $\pi^8$ and a unit times $\pi^k$ is a Gaussian sum over $k\le8$ binary parameters. Put $\omega=e^{i\pi/4}$, $\rho=1-\omega$. In $\mathbb Z[\omega]$, 2 is a unit times $\rho^4$ and $\pi$ a unit times $\rho^2$. For example, each conjugate of $1-\omega$ is an associate by the geometric series identity in both directions, and the product is 2. Also $1-\omega^2=(1-\omega)(1+\omega)$ is an associate of $\pi$. The summand is a product of factors $\omega^{L(t)}$ with $L$ affine binary, fourth-root linear phases and quadratic signs. A parity in ordinary integer variables has degree-$j$ coefficients divisible by $2^{j-1}$ for $j\ge1$, by expanding the product of $1-2t_i$. Thus each degree-$j$ coefficient of $1+(\omega-1)L(t)$ is divisible by $\rho^j$. The linear phases and the signs $1-2t_i t_j$ have the same property. This persists in products with $t_i^2=t_i$. Summing a monomial of degree $j$ contributes the additional factor $2^{k-j}$, so the numerator is divisible by $\rho^k$. For a Gaussian integer this gives divisibility by $\pi^{\lceil k/2\rceil}$, since reducing modulo $\rho$ on Gaussian integers is reduction modulo $\pi$ and a factor $\pi$ removes exactly two factors of $\rho$. This proves the claim. If $k\le7$, the exponent 12 can be replaced by 11.

Consequently, in a six-term expansion of the unnormalized $\Pi_p c$ with no shared signed check after decoding, each coefficient belongs to $\pi^{-5}\mathbb Z[i]$. The isolating bra lives in the same code, so applying it to $\Pi_p c$ is the same as applying it to $c$. If $p$ is diagonal, the stronger lattice $\pi^{-4}\mathbb Z[i]$ holds since each such bra has support dimension at most seven.

## A second shared check

Suppose two columns share $-p$. On measuring $p$ there are six surviving terms in a minimum expansion of $\Pi_p c$ on seven logical qubits. Suppose they have no shared signed check. The following calculation rejects this hypothesis for every allowed $p$. In particular the calculation allows eight equatorial letters.

Use the same measurement basis construction as for the first check. Every basis of a proposed central column in the $p$ code is obtained by restricting a physical eight-logical-qubit Pauli eigenbasis to the rows with the same $p$ sign as the center. In fact the decoded unsigned group lifts with the measured generator to the full group. This restriction is a binary hyperplane through the recentered origin. Reading the binary labels in increasing order gives linear coordinates on it, since this amounts to omitting the least significant bit present in its defining equation. The basis change is Clifford. All norms here use the original unnormalized projection.

For $u$ on the selected hyperplane put
$$
 Y_u=\pi^{12}\langle A_u,c\rangle,\qquad
 n=32\|\Pi_p c\|^2=16(1+\langle c,p c\rangle).
$$
A single Gaussian unit common to all $Y_u$ is immaterial. In particular these coordinates can be computed as the transform entries from the first calculation times $\pi^{4-k}$. They are Gaussian integers and $\sum_u |Y_u|^2=128n$. The allowed outcomes give $12\le n\le24$. To check the sign convention, represent the center at the physical strings $o+Ut$ with sign $(-1)^{q(t)+b\cdot t}$. A group element has flip $x=Ui$ and phase mask $z'$ satisfying
$$
 z'\cdot Ut=q(t+i)+q(t)+q(i).
$$
Its eigenvalue sign for the center is given by the binary exponent
$$
 q(i)+b\cdot i+z'\cdot o+|x\land z'|/2.
$$
Its change of sign over the basis is the evaluation of $i$ on the change of linear sign plus the evaluation of $z'$ on the change of origin. `Model` constructs all 255 such nontrivial labels modulo physical parity using the dual of the basis of $E$. Multiplying by physical parity complements the phase mask and changes the label sign by $(-1)^{|x|/2-|x\land z'|}$. In this real basis $|x\land z'|$ is even, giving $(-1)^{|x|/2}$. After this reduction, a nonidentity label has zero cat expectation unless it has only identity letters outside a nonempty flip set. In that case the unsigned product of equatorial letters has expectation $2^{-|x|/2}$ by the two product endpoints. The program checks the norm sum for every retained outcome.

### Choice of center

Write $z$ for the number of orthogonal companions, $a=5-z$. The inverse Gram bound with $1/\sqrt{128}$ instead of $1/16$ gives a center satisfying
$$
 6|Y_0|^2 \ge n(128-a\sqrt{128}).
$$
In the original eight-qubit calculation $|Y_0|^2=16F$, so $F>8$ and $k\ge4$. For this step include dimension four in the support enumeration. All comparisons use the strict upper bound $11314/1000$ on $\sqrt{128}$.

By the isolation lemma, in unit Gaussian-rational phases the coefficients are $X_j/\pi^5$, with nonzero Gaussian integers $X_j$. After deleting the center row the five companion columns, scaled by $\pi^7$, have Gram matrix bounded below by
$$
 L I,\qquad L=128-4\sqrt{128}-a.
$$
Indeed their scaled squared norms before deletion are 128, the off-diagonal moduli at most $\sqrt{128}$, and the deleted row has squared norm $a$. Write $S=128n-|Y_0|^2$. The sum $T$ of the five companion coefficient norms $|X_j|^2$ satisfies $LT\le S$. With $t$ active orthogonal companions at an off-center coordinate, Cauchy's inequality gives
$$
 L |Y_u|^2\le (a+2t)S.
$$
When this demands all $z>0$ orthogonal companions at some labels, all corresponding linear functionals must be 1 there and 0 on the span of pairwise differences. In particular every difference-span label uses only the $a$ nonorthogonal companions. The $z$ functionals are distinct, since two equal ones would give a shared opposite signed check. If the span of differences has size $m$, at most $64/m$ distinct functionals are available, or none if a forced label lies in the span. When $a=0$, a nonzero common kernel label must have zero target amplitude.

### Exhausting the coefficients

The `six` namespace in `centers.cpp` groups the remaining possible centers by $n,z,Y_0$ and the set of other Gaussian amplitudes modulo fourth roots. It enumerates the five nonzero Gaussian integers with $LT\le S$ up to unit and permutation within the two types. The first $a$ are then oriented with all possible phases, since one can choose unit phases on their columns to give scaled entry 1 at the origin. Write $b$ for the sum of these oriented coefficients. The coefficient on the central column must satisfy
$$
 Y_0-b=\pi^7 X_A\ne0.
$$
It suffices to check divisibility of the norm by $2^7$. If $p$ is diagonal, all six coefficient norms must also be even by the stronger isolation bound.

Each other coordinate is a sum of the $a$ full-support coefficients times Gaussian units and the remaining coefficients times zero or a unit times $\pi$. The checker enumerates this small alphabet. It also checks the exact norm equation. Before deleting the origin the squared norm of the five-term sum is $S+|b|^2$. It equals $128 T$ plus 16 times a sum of ten integers, one per pair. For a pair with coefficient product $X_i\overline{X_j}=r+is$, its integer belongs to $\{0,\pm(r+s),\pm(r-s)\}$. This follows from the off-diagonal entries being zero or $8(1+i)$ times a unit. The bit set `valid` computes the possible totals, retaining independent choices as a relaxation. All needed totals lie in the recorded range by the explicit bound on the sum of absolute contributions. Only complete Gaussian alphabet decisions are used to reject a coefficient tuple. Grouping by profiles saves repeated work and every surviving tuple is tested on its original coordinates.

### Linear and quadratic consistency

At each of the 127 off-center coordinates enumerate the allowed phase choices for the given coefficients and target entry. For a full-support companion record the parity of the fourth-root exponent, relative to its entry at the origin. For an orthogonal companion record whether it is active. These five bits must be a linear function of the seven-bit label. The mask `w[u]` records all possibilities for that label. Set `w[0]` to allow only zero. Intersect the mask at $u+v$ with the binary sum set of the masks at $u,v$. Every deletion is necessary. Skipping some expensive intersections is harmless. Every activation bit and every difference of two activation bits takes each binary value 64 times. This gives another necessary test.

Only full-support cases remain after these tests. The exponent of a full-support companion can be written as its parity bit, evaluated as an integer, plus twice a binary quadratic polynomial with zero constant. Indeed the carry of a sum of binary variables into the second bit is the sum of their pairwise products modulo two. For each label, take the possible five sign bits after allowing its remaining parity assignments. Every binary linear combination constant on that set gives a linear equation in the five sets of $7+21$ unknown polynomial coefficients. The checker performs binary elimination and obtains an inconsistent equation in every remaining case. This proves that a second shared signed check is necessary.

The full run retains 97,175 center cases in 1,639 profiles. It tests 56,382 center and coefficient combinations, of which 242 reach binary elimination and none pass.

## Two commuting outcomes

We have reduced the problem to signed outcomes $p,q$. They commute with $D$ and with one another, and are independent modulo $D$. Two terms have check $-p$ in the original sum, and at least two of the six terms of $F_p$ have check $-q$ after decoding. Thus
$$
 H_{pq}=\Pi_q F_p
$$
has rank at most four. Here and below $q$ is a label in the $p$ code. Multiplying its physical representative by $p$ or by $D$ does not change it there.

For a first outcome put $w=|x|$, the number of equatorial letters, and $l$ the smaller of the numbers of $Z$ and $I$ letters. The type used in the code is $100w+10l+\delta$, where $\delta$ is one for negative cat expectation and zero otherwise. To compute the expectation, each equatorial letter contributes $1/\sqrt2$ on $t$ and its negative on $u$. If there is an $I$ the cross terms vanish. If all diagonal letters are $Z$, first multiply by $D$. The sign correction on doing so is $(-1)^{w/2-|x\land z|}$. In particular, if $l>0$ the expectation vanishes.

These types suffice. Besides permutations and even twists, conjugation of the state in the computational basis followed by a phase gate $\operatorname{diag}(1,i)$ on each site fixes the cat and exchanges $X,Y$ without changing $Z$. To exchange the equatorial letters on a prescribed set $t'$, use twists there when its size is even and the antiunitary followed by twists on the complement otherwise. A $Z$ on a twisted site changes sign. When $l>0$, twisting one $I$ and one $Z$ can reverse the overall sign. This proves the claimed reduction, including all signs at $l=0$. Remove types 20 and 201 by the two-site exclusions. There are 16 first types.

For each canonical $p$, `scanroot` loops over both signs of every allowed second label before quotienting, covering $8(2^{14}-1)$ physical representatives. It takes orbits under multiplication by $D,p$ and explicit symmetries fixing $p$. This gives 1,615 ordered representatives. The second pass reconstructs the orbits modulo the two fixed checks and checks their sizes. All these targets are nonzero. We decode all additional checks of $H_{pq}$, giving a target on $n=4,5$ or $6$ bits with no checks. For minimum expansions it suffices to classify this smaller target by the first elementary fact above.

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

We must cover this possibility even for certain nonminimum quartets. The tests in this section work directly on the four columns in question.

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

Finally, `Phase` enumerates all distinct nonzero activation forms for the orthogonal columns, subject to the label masks. On an active hyperplane eliminate a pivot and use the remaining bits as affine coordinates. On each support the low exponent bit is affine and the high bit quadratic. For full columns the constants are zero because their phases at the origin were absorbed into the coefficients. For the other columns allow both constants. This parametrization follows from the same binary carry formula as before.

Each coordinate has at most 64 possible tuples of the two exponent bits on each of the three columns. Keep all tuples with the exact sum. Inactive bits are recorded as zero. Binary elimination restricts each coordinate to the equations already known. Equations constant on a remaining set are found by taking the annihilator of its difference span. Repeat and, when needed, branch over every remaining tuple at one unresolved coordinate. An empty set or an inconsistent equation eliminates that choice. At a leaf the vectors are determined and their sum and ray conditions are checked. Test each pair for absence of a shared check by overlap or direct intersection. Inverting the transform gives the weighted quartet at scale 32. The program checks the sum again in the original coordinates.

### Outcome census

The census retains 93 of the 1,615 ordered representatives. In the recorded replay, 491 representatives required separate rejection tests, 472 by the counting shortcut after the pair and shared-quartet tests and 19 using the full basis search. The number of separate searches may depend on how many equivalent targets the matcher identifies. A failed match always entails a fresh test.

There are three retained rank-three seeds, numbered 2, 9 and 460, with 16, 16 and 1 weighted triples after compression. The first two have five and four free bits. Seed 460 has six. All twenty remaining seeds have rank four. No unshared quartet survives for these twenty or for 460. The twenty catalogs contain a total of 120,451 weighted quartets. For 460 the shared search returns 26,418 quartets, apart from possible ray splits. Every one has a pair with at least four common signed checks, as would a split. The first two rank-three seeds will be handled without assuming their four-term expansions are minimum.

In the twenty rank-four catalogs, count pair intersections on all six bits, restoring any extra check. In every row the maximum signed dimension is at least two. Rows with maximum exactly two occur only at seeds 38 and 300 on five free bits and 50, 155, 163, 312, 461, 462 on six free bits. These statements are checked by `catalogs`. For type 200 no second outcome remains at all. Thus neither sign of an equatorial pair can occur as a shared check of the original expansion.

## Can the six terms come from the original eight?

For fixed $p$ call a signed second outcome **available** if its representative was retained. A shared check in $F_p$ must have an available opposite. No four of the six terms can share a check, since every available outcome has rank at least three. In particular at a rank-four outcome exactly two terms are killed. We give the order of the exclusions explicitly to avoid assuming a stronger first-measurement restriction than has been proved.

### Two checks shared by the same pair

Call this a **plane**. Write $q,r$ for the opposite outcomes of independent shared checks in $F_p$. Then $s=-qr$ is available too, with the same two terms killed. The program enumerates these triples modulo the physical symmetries fixing $p$. For now set aside type 10. Among the 143 plane representatives, 127 have at least two rank-four outcomes. All other planes have three rank-three outcomes.

Order a plane with rank-four outcomes $q,r$ first. In the simultaneous sign coordinates $(++,+-,-+,--)$ for $q,r$, only the last sector can contain the two killed terms. Each of the four other terms must supply a nonzero column to each of the $q$ and $r$ lists. Thus their first three sectors can be read from two weighted quartets, with matching first sectors. If $s$ also has rank four, the two middle sectors together must match its weighted quartet too.

`Channel` takes the catalog through the verified change of coordinates, restores any extra fixed bit and embeds in the seven-bit $p$ code. Each quartet then sums to $32\Pi_q F_p$ in the common integer representation of $F_p$. `Action` transports to the rest of the physical orbit and checks the signed labels and the target. `Slice` aligns the two measured bits by successive splits. If the second label has opposite signs on the halves, the two decoders differ by a conditional Pauli correction, still Clifford. The matching enumerates all permutations consistent with the shared sector, including repeated zeros. All comparisons use actual weighted vectors.

Here is how `Restore` finds the fourth sector of each surviving column. Its nonempty sectors form an affine set of bit pairs, since projection of an affine support is affine. The slices on them are phased Pauli translates of each other.

* If just one of the first three is nonzero it must be the first. The last can be zero or any phased translate.
* If two are nonzero the last must vanish. Test for the translation between the two.
* If all three are nonzero, find a phased Pauli taking the first to the second. Its action on the third gives the fourth up to sign. Indeed, a stabilizer generator translating by the corresponding bit pair acts on the remaining qubits by a fixed Pauli with only a sign depending on the starting sector. Any other choice agreeing on the first differs by a stabilizer of the first, which has definite sign on its Pauli translates.

Subtract these choices from the required fourth sector and solve the remainder as an exact weighted pair. A zero or ray remainder contradicts minimality of the six. The checker reconstructs all six columns, verifies each ray and checks their sum at scale 256. It finds 180,905 candidate sums, all at $p=3584,7680,-15$, namely types 30, 40, 401.

Two tests suffice to eliminate them.

* If three terms in $F_p$ share three independent checks, at least one lifts in common to the original expansion. This violates the Bell bound.
* Suppose two terms share a signed group of dimension $h\ge2$. In the section acting identically on the two halves, lift characters agree at least on a hyperplane. For every nonzero element of that hyperplane, the opposite first outcome defined by their common lift must be admissible. `permits_pair` chooses every possible hyperplane kernel and every linear character on it. It represents the latter by ambient characters modulo the defining functional. This also covers agreement on the entire space. Reject if there is no such choice. The initial forbidden types are 20, 200, 201.

The first test excludes 1,344 sums and the initial pair test excludes another 161,775. To reject the remaining 17,786, the pair test additionally forbids types
$$
 230,410,420,600,601,610,801. \tag{2}
$$
This is justified next, using no plane rejections dependent on (2).

### Rank-four outcomes without a plane

The following argument applies for a given $p$ when no plane and no shared check with rank-three opposite is possible. Every quartet for a shared outcome then has maximum pair intersection exactly two on all six bits. A dimension of three or more would lift to a plane. The census gives the other inequality.

First handle seeds 38 and 300. They have one extra check. In $F_p$ split into two bits using the measured $q$ and the opposite $r$ of a lift of this extra check. The $(++)$ sector vanishes on every term. It vanishes on each surviving term by minimality of the quartet and on each killed term by definition. Each original term thus occupies at most two of the other three sectors, by affinity. The three outcomes $q,r,qr$ cut out those sectors individually on this support. Each sector needs at least four terms. Indeed if it has at most three, the corresponding measurement kills at least three and its available outcome would have rank three. So each has four, each term occurs twice, and exactly two terms join each pair of sectors.

`arms::run` checks the three induced quartet lists. The extra fixed label adds one to all intersection dimensions, so on the five remaining bits the maximum must be at most one. For each column record the unsigned group and one nonzero entry modulo fourth roots. Both are unchanged between the two sectors containing that term. A quartet must therefore split into two pairs of these keys, one present in each of the other lists. Repeatedly remove rows with no such split. All lists become empty in the 14 representative cases.

The six-bit cases that are left use the six seed numbers listed above. For each $p$ keep all such second outcomes provisionally live. For a quartet, each of its four columns must choose a single lift character on the span of all checks it shares with the other columns. `Candidates` enumerates all such characters. Agreement of two characters on a check forces a shared check in $F_p$. Two agreements for the same pair would give a plane. A repeated lifted check on different pairs would force a rank-three opposite or worse. Every agreement must have an opposite in a live orbit. `Coarse` uses the pair test first, allowing extra possibilities in this preliminary pass, then enforces the simultaneous conditions. Remove an orbit when no quartet works. This eliminates all 14 initial orbits. The iteration is separate for each $p$.

For each type in (2) there are no rank-three outcomes at all and no reconstructed plane sums. Therefore the preceding argument excludes those types outright. This justifies the stronger pair test and eliminates all planes involving a rank-four outcome for every type other than 10. Below, whenever the remaining rank-three cases and planes have been excluded for a type, the same rank-four argument finishes it.

### The exceptional triple

Seed 460 occurs only at types 800 and 10. At $p=255$ (type 800) its second outcome $q=130560$ is the only rank-three one in the entire $p$ code. Hence no plane is possible. If four terms survive, their high intersection found in the census forces a plane. If three survive, the selected slice has just one weighted triple. There are $257^3$ ways to lift these terms since the halves have length 64. The complementary residual must have rank exactly three by minimality. It must have no checks, and its three columns must share no check in any pair. Otherwise two of the three terms supported entirely on that half would share a second check in addition to $-q$.

`Lift3` acts by adjacent swaps of the eight flipped sites, explicitly transporting the two slices, all three terms and all shifts. It obtains 6,907 orbits. Every residual is zero, has a fixed check, or fails the unshared three-term counting test with the pair spectrum filter. Thus type 800 is eliminated.

## The local rank-three outcomes

We now treat the other two rank-three seeds, first at types $30,40,210,220,400,401$, leaving type 10 for the end. Take the first $m$ physical sites, with $m=3$ for $30,210$ and $m=4$ for the others. Write $x$ for their bits. Write $y$ for all but the last of the remaining bits, with the last equal to $\operatorname{par}(x)+\operatorname{par}(y)$ modulo two. In these coordinates the first measurement acts only on $x$. After it, call the active $m-1$ bits $A$ and the other $8-m$ bits $B$.

For $e=\operatorname{par}(x)$ the original unnormalized amplitudes factor as
$$
 i^{\lceil |x|/2\rceil} b_e(y),\qquad
 b_e(y)=i^{\lfloor (|y|+1-e)/2\rfloor}.
$$
The two $b_e$ are independent. Local labels on $A$ are obtained by taking the Pauli commutant of $p$ on the first $m$ sites modulo $p$, correcting an odd flip by a flip on the final physical site. This is simply the parity encoding above. `check_active` checks that the available local outcomes are exactly those with seed 2 or 9. For each, the physical flip on the active block is even. By applying $I+p,I+q$ separately to the two parity components of the active factor, `sectors` finds that just one component remains, and its ray has the full group $M_q$ of $m-1$ independent local checks including $q$. Thus in the $p$ code
$$
 \Pi_q F_p=\text{a local stabilizer term on }A\ \otimes b_e .
$$
All planes still possible here are entirely local, because each would have only rank-three outcomes. At type 10 we will use the same local factorization with $m=3$ for seed 2 after independently ruling out every plane.

### A rigidity argument for four survivors

We show that every term surviving $q$ carries all the local checks of the displayed product after projection. This is automatic for three survivors by minimality. Consider four. No pair in the $q$ slice can share four independent checks. They would lift to at least three in $F_p$, commuting with and independent of $q$. Those cannot all be local, since adding $q$ would exceed the local isotropic dimension $m-1\le3$. This would give a plane with a nonlocal member.

Here are the finite facts used in the argument. For each $b_e$ on four and five bits, `triple_facts` builds the 16 triples. Normalize squared norms relative to the target. Each triple has two terms of mass $1/2$ and one of mass $1/4$. The 48 terms have distinct rays. Within one parity the 32 heavier rays have distinct unsigned groups, and the 16 lighter rays share a further group. For two distinct terms, if their difference is a stabilizer term, they come from different triples, have equal mass, and their difference has mass $1/2$. This last assertion is tested on all unordered pairs, with 360 ray differences per list. These facts persist on tensoring with a fixed local stabilizer, under a common nonzero rescaling, and under a Clifford change of coordinates.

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

### Four active sites

On the three decoded active bits enumerate each possible group of local checks of a full column in $F_p$. These include the trivial group. The counts by dimension are $1,126,1260,1080$. The enumeration adjoins commuting independent signed labels in increasing order of the least unsigned label in the new coset. For a shared local check $-q$ the opposite must be available. Each group must either contain $-q$, or supply the local checks of $M_q$ after projection. Thus if it already contains $q$ it must contain $M_q$, and otherwise its intersection with $M_q$ must have dimension at least two by lifting. Test these conditions simultaneously for every shared local check.

`incidence` takes one distinguished shared check from the 14 representative outcomes, chooses two or three columns carrying it and the rest surviving, and enumerates multisets in each part. A fourth occurrence of any check is impossible. Three columns may not have three independent checks in common by lifting to the original expansion. The 109,375 remaining assignments all have exactly four shared local checks, each on three terms. The six terms carry the six distinct two-element subsets of these four checks.

Consequently the four labels commute pairwise. Their four opposite projections are minimum triples. Each column appears in two triples, and any two triples have exactly one common column. Its $B$ ray has the same unsigned group in the two appearances. Indeed the column already carries two independent commuting local labels. If one of its surviving projections acts trivially, the column is already a product, which suffices. Otherwise the two projecting labels agree modulo the two fixed labels up to sign, since all four lie in an isotropic space of dimension at most three. The two slices then either agree or are Pauli translates.

For the four-bit $B$ lists, the two parities have the same 32 heavy unsigned groups, disjoint from the light group. A heavy group determines the other heavy group in its triple, even across parities. The code checks this by a single dictionary for both lists. Follow a heavy term from one triple to the other in which its column occurs. The partner heavy group repeats on two **different** columns, since only one column occurs in both triples.

At type 40, $p$ fixes the even parity of the active sites, so both appearances of the partner have the same parity and hence the same signed $B$ group. Each column before projection has at least a three-dimensional subgroup of those four checks acting on $B$ alone, by taking the kernel of its lift character. The two subgroups share at least two independent signed checks on $B$, a forbidden nonlocal plane.

At types 220, 400 and 401, even if the parities differ, the two columns have at least one signed $B$ check in common, losing at most one dimension to the relative sign. But here no plane is possible at all. A local plane would give two columns sharing two of the four local checks, excluded by the incidence result. And any nonlocal shared check would have rank-four opposite, whose quartets at these types all have maximum intersection at least three by the catalog, forcing a plane. This completes the four-site argument.

### Three active sites

There are now two active logical bits. Fix an available local $q$ opposite a shared check. Use $q$ and an independent $r$ in $M_q$ as the two measured bits. By rigidity the $(+-)$ sector vanishes on each term. The other three sectors, selected individually by $q,-qr,-r$ on this support, are all nonzero. `sectors` evaluates each with unnormalized projectors on the two parity components of the active block. Each has one parity $e$ and target proportional to $b_e$. The squared norm ratios are $2:1:1$. Call the sector of larger norm large and the other two small. The checked parity patterns are as follows.

* For type 210 ($XXZ$) the two small sectors have opposite parities.
* For type 30 ($ZZZ$) all three parities agree.
* For type 10 ($Z$) the two small parities agree and the large one differs. Here we use only the two representatives of seed 2, using the first two sites after the fixed site.

Use unit Clifford normalizations with Gaussian denominators. The factors multiplying $b_e$ may be taken to be $1+i$ for the large sector and 1 for the others, up to fourth roots and an overall scalar. Indeed the original amplitudes scaled by 16 have norm squared 256, the selected first outcome has half of this, and $\|b_e\|^2=32$. Thus the three factor norms squared are exactly $2,1,1$. They are Gaussian dyadics, so the claimed unit freedom follows. We may rotate each sector by a fourth root for the necessary conditions below. Also $b_1(y)=i^{-\operatorname{par}(y)}b_0(y)$. This diagonal Clifford exchanges the parities up to a Pauli, since its square is $(-1)^{\operatorname{par}(y)}$. Simultaneously exchanging all parities preserves the matching tests. Any additional Pauli on a single sector leaves unsigned groups unchanged and permutes the allowed phased translates.

Each term meets at most two sectors. On both it has the same unsigned $B$ group $G$ and the same squared norm. Moreover the six terms have **distinct** $G$. On a column meeting two sectors, at least a hyperplane of $G$ fixes it with signs on $B$ alone, by comparing the two sign assignments. Repetition of $G$ on another column would leave at least $5-2-1=2$ independent common signed checks on $B$, a forbidden nonlocal plane.

Each populated sector has at least three terms. No two terms there can share two independent signed $B$ checks. Indeed the sector can be selected by one measurement since its companion sector is empty on every term. The projected terms also share the remaining fixed local label. At least two of these three checks would lift together in $F_p$, including a nonlocal one.

### Lists on the five remaining bits

`Deck` rebuilds all admissible three- and four-term sums for $b_0$. The triple and shared-quartet algorithms apply without modification. A split residual is again impossible because it would have at least three shared checks. For the unshared calculation take $v=b_0$, $b=8$ and $N=16$ in the basis test. The needed lattice follows directly by appending the parity bit to the support of a five-bit bra. Its Gaussian numerator is divisible by $\pi^{\lceil k/2\rceil}$ by the same polynomial argument, and $k\le5$. Hence $\pi^4\langle s,b_0\rangle$ is integral. This is precisely the required condition on $v/\pi^8$.

At scale 32 the checker obtains 16 triples, 960 unshared quartets, and 63,648 shared quartets with pair intersections of dimension at most one. Apply the diagonal Clifford for the other parity, and include both mass scales. A key is the pair $(G,\text{squared norm})$ in this common scale. If a group occurs in two lists in a solution it must be the same column with the same key. The only possible term masses before doubling are 8,192, 16,384 and 32,768. This follows by direct checks of all the terms.

For equal parity at different scales the program checks that a triple has no key in common with any triple or quartet. With a quartet some key would be needed since $3+4>6$. With another triple the light group necessarily repeats with a different mass. Thus these combinations are impossible.

Suppose first that no sector needs more than four terms. For a row of length $k$, at least $k-3$ of its keys must occur in each other sector and at least $2k-6$ distinct keys must occur in their union, since a term occurs at most twice. Delete rows failing these lower bounds against the other two lists, and repeat. For types 210 and 30 only triples remain. The large sector has a small sector of the same parity, which we have just ruled out.

### A sector with five or six terms

In this case the other two lengths are three and either three or four, since the total is at most twelve. Start with type 210. If the two known parities agree, they are a large and a small sector, already excluded. Otherwise normalize the triple to parity zero and the other known list to parity one. Try each possible position of the large sector, with the opposite parities on the two small sectors.

Suppose the second known list has length $j$ and shares $l$ groups with the triple. All repeated groups must have matching keys. The number of unused terms is $3-j+l$. The $l$ shared terms cannot occur again. Thus the last sector can have at most $6-l$ terms. For every compatible pair of lists allowing length at least five the code verifies that the unused count is zero. It takes all five- or six-element subsets of the symmetric difference of the two known key sets.

For a prescribed key the last-sector term must be one of the 128 nonzero phased Pauli translates of a stored term having that key. Indeed it is related by such a translation to its occurrence in a known list. Any two stored representatives with this key are themselves phased Pauli translates. They have the same unsigned group and their signs can be matched by a Pauli. The nonzero entries are Gaussian integers of the same power-of-two squared modulus, so the remaining phase is a fourth root.

To reduce the number of sums, permute the six physical sites of the $B$ block and use a twist on the first two. In the encoding with last bit $e+\operatorname{par}(y)$, the action is the same on unsigned groups for either $e$. A permutation involving the last bit changes only by a translation when $e$ changes. The twist flips the first two bits and contributes $i^{1-|y\land 3|}$. `move6` checks the targets and the induced permutations of keys. The orbit search retains all required choices of target parity and scale. For the resulting 31 five-term and 6 six-term lists, `hunt` tabulates two- or three-term partial sums and looks up the complementary three-term sums, checking exact equality on collisions. None works. This eliminates type 210.

For type 30, neither small sector can have length three. Such a sector is selected by one label, so three terms in $F_p$ would share its opposite. At least two must lift with the same choice among the two preimages in the original expansion. The program checks that both possibilities for the opposite first outcome have type 200, 201 or 210, all excluded. Thus a length-three sector must be large, and a small sector of length at most four would have the same parity, again impossible.

### The last first outcome

At this point every type other than 10 has been excluded. To spell out the implication, without a shared rank-three opposite there is no plane left at those types, and the rank-four argument then removes every remaining possibility for the required second shared check.

Take $p=512$ of type 10. For every available second outcome the program checks that **neither** possible lift has type 10. Hence no pair in $F_p$ shares two independent signed checks, by the lift bound, and no three terms share even one, by the two choices of lift. This excludes every plane and excludes three survivors at a shared outcome. It also excludes seed 460 with four survivors by its high intersection.

For seed 2 use the three-site argument. Every sector has at least four terms, since a length-three sector would give three killed terms on its selecting label. All three therefore have exactly four terms and exactly two terms join each pair of sectors. With large parity zero both small parities are one. Apply the same row deletions, even allowing triples in the other lists as a relaxation. For each remaining large quartet split its four keys into two pairs in all three possible ways. In no split can both pairs be found among small quartets. This excludes seed 2. Finally the rank-four argument applies also at type 10.

We have exhausted the first outcomes and contradicted the necessity of a shared check. Consequently $\chi(\mathrm{cat}_9)\ge9$, as claimed.

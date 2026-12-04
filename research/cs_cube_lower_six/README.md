# Three controlled-S states have exact stabilizer rank six

Yuchen Liu, School of Physics, Peking University, Beijing 100871, China.

Let $t=(1,1,1,i)^T$, $T=t^{\otimes2}$, $V=t^{\otimes3}$, and $|CS\rangle=t/2$. We allow arbitrary complex coefficients and arbitrary pure six-qubit stabilizer rays, including states entangled across copies. We prove $\chi(|CS\rangle^{\otimes3})=6$. The main exclusion is that no five such rays span $V$.

For the upper bound put $u=(1,1,1,1)^T$, $z=(1,1,1,-1)^T$ and $e=|11\rangle$. Then $t=u+(i-1)e$ and $T=(1+i)u\otimes u/2+(1-i)z\otimes z/2-2e\otimes e$. The latter equality is checked on the cases where zero, one or two blocks equal $11$. Tensoring the two expressions gives six stabilizer terms, since $u/2=|++\rangle$, $z/2=CZ|++\rangle$ and $e$ are stabilizers. The [registered six-term witness](../../bounds/CS-m3-upper-6.json) is also checked symbolically by [stabrank_verify.verify_upper](../../verify_challenge/stabrank_verify.py#L316). The proof of the lower bound follows. [Standalone paper, revised 4 December 2026](https://github.com/xiaoxiaoy0819/cs-stabilizer-rank/releases/download/cs3-2026-12-01/CS3-exact-rank-2026-12-01.pdf) · [Lower-bound submission](../../bounds/CS-m3-lower-6.json)

## Structure of the proof

| Step | Mathematical argument and finite result |
|---|---|
| Signed Pauli measurement | Two terms fixed by the same signed nonidentity Pauli vanish in its opposite outcome. Of 8,190 such outcomes, 8,136 yield rank at least four. The other 54 have intrinsic rank three, yet at least four original indices must survive. The 18 $Z$ cases follow from the incompatible weighted magnitudes. The 36 $X$ cases reduce to 18 exact orbit matches with zero solutions. Hence every pair of columns has overlap modulus 0 or $1/8$. [Main lemma](#pairwise) · [Inheritance and Z cases](#inheritance) · [X cases](#matching) |
| First anchor | Enumerate all 315,057,600 six-qubit rays. A Gram bound first gives fidelity at least $1/10$ (418,472 rays, 44 orbits). The exact phase and lattice test raises it to $29/256$ (201,896 rays, 32 orbits). [Proof and finite tests](#gram) |
| Second anchor and pair classes | Project away the first ray. The residual forces a second column above an integer threshold. The 32 first representatives have 376,001 tagged second choices. Removing 102,222 with a common signed stabilizer leaves 273,779. The group fixing each first ray reduces these to 13,187 ordered pairs. [Selection inequality and orbit coverage](#seconds) |
| Joint Pauli exclusion | Two signed commuting checks kill both anchors. Nine decoded four-qubit targets have rank at least four. Physical checks transport those exclusions to 13,186 pairs, leaving row 5735. [Field arithmetic](#field) · [Signed-subgroup receipts](#joint) |
| Last pair | For the constant column and the three-edge graph column, the coefficient constraints leave 564 pairs. Six three-qubit tests leave 129, 92, 27, 9, 6 and 5. A four-qubit test excludes each of the five. [exceptional.initial](exceptional.py#L111) · [exceptional.screen](exceptional.py#L140) · [exceptional.check](exceptional.py#L164) |

## The 54 single-block outcomes

The sign of a shared stabilizer determines which outcome kills both columns. For example, two columns fixed by $+X\otimes I$ disappear in the **negative** outcome. The resulting target has rank three. To derive a contradiction one must keep the same five original coefficients across both outcomes. Lemma 3.2 (pp. 4–5) does this before proportional projected terms are combined. [Signed outcomes and the overlap lemma](#pairwise) · [single_pauli.verify](single_pauli.py#L124)

| Step | Where to check the argument | Finite input or output |
| --- | --- | --- |
| Inherit the auxiliary factor | For the two-copy target $T$ and an auxiliary stabilizer $h$, each term of a three-term representation of $h\otimes T$ factors on $h$. Fixing the measured bit leaves one auxiliary qubit in both applications, as in Lemma A.2 (p. 15). The repository proof allows any number of auxiliary qubits for this same $T$. [Inheritance proof](#inheritance) | The 16 optimal weighted triples have one point column and two full-support columns each. The 32 full-support rays have distinct projective Pauli orbits. [matching.recover_deck](matching.py#L211) · [matching.check_table_transport](matching.py#L169) |
| Exclude the 18 signed $Z$ outcomes | If only three indices survive, a companion term must occur in an optimal triple in a complementary contraction. Its nonzero modulus would lie in both $2M$ and $\sqrt{2}M$, where $M=\{2,1/\sqrt{2}\}$ refers to weighted entries of the unnormalized two-copy target. The sets are disjoint. See Lemma 3.2 (p. 4). [Incidence and modulus argument](#inheritance) | [two_copy.cpp main](two_copy.cpp#L179) |
| Exclude the 36 low-probability $X$ outcomes | The same coefficients in the two rows force equation (3) (p. 5). Appendix A.3 and Table 4 (p. 16) list every compatible shared position for that equation. [Derivation of the matching equation](#matching) | The integer matcher checks 18 position pairs, finds zero matches, and recovers its planted positive control. [matching.match](matching.py#L51) |

<a id="pairwise"></a>

## Pairwise Pauli restriction for an exact five-term decomposition

Put $t=(1,1,1,i)^T$, $T=t^{\otimes 2}$, $V=t^{\otimes 3}$ and $\psi=V/8$. Here $T$ is a four-qubit vector consisting of two controlled-$S$ copies. A term is a scalar times a pure stabilizer ray. The scalar is an arbitrary complex number. Global normalization has no effect on span membership. All counts of surviving terms below refer to original summand indices, before equal projected rays are combined.

**Claim.** If $\psi$ had a five-term decomposition, two distinct summands could not both be fixed by the same nonidentity signed Hermitian Pauli $g$. Every pair of normalized columns would therefore have overlap of modulus $0$ or $1/8$.

### The opposite measurement outcome

If $gs_1=s_1$ and $gs_2=s_2$, the projector $(I-g)/2$ kills both. Each of the three other columns projects to zero or to a stabilizer ray. Indeed, for a nondeterministic Pauli measurement one replaces an anticommuting stabilizer generator by the measured signed Pauli and adjusts the others to commute with it. Fixed stabilizer bras, Clifford operations and removal of a fixed measured bit preserve this property. The proof below shows that at least four original terms must survive every outcome.

For each unsigned tensor product $P\in\{I,X,Y,Z\}^{\otimes6}\setminus\{I^{\otimes6}\}$ take both signs $\epsilon=\pm1$. There are $2(4^6-1)=8190$ outcomes $(I+\epsilon P)V/2$. On one two-qubit block let $R_X=X\otimes I$ and $R_Z=Z\otimes I$. For each permutation $\pi$ of the four labels, $U_\pi|j\rangle=t_{\pi(j)}\overline{t_j}|\pi(j)\rangle$ fixes $t$. Each permutation is affine over $\mathbb F_2^2$. The phase is the difference of two point-indicator exponents, with even quadratic coefficient, hence is Clifford. Conjugation uses $P(u,v)=i^{\mathrm{wt}(u\mathbin{\&}v)}X^uZ^v$. The 24 permutations give one signed $R_X$ representative on each of twelve unsigned axes, and both signs on each of the other three axes for $R_Z$. The enumeration records all conjugations with signs. [single_pauli.local_symmetry](single_pauli.py#L36) · [single_pauli.verify](single_pauli.py#L124)

| Opposite outcome being tested | Physical outcomes | Reason at least four original terms survive |
|---|---:|---|
| Pauli acts on two or three CS blocks | 8,100 | Four-qubit contraction has rank at least four |
| Positive canonical $R_X$ outcome on one block | 36 | Four-qubit contraction has rank at least four |
| Either $R_Z$ outcome on one block | 18 | [Two-cell proof](#inheritance) |
| Negative canonical $R_X$ outcome on one block | 36 | [Local X proof](#matching) |

The sign of the *common stabilizer* is opposite to the retained measurement outcome. In particular a common positive canonical $R_X$ requires the **negative** $R_X$ calculation in the last row. Block permutations and the $U_\pi$ act on all original columns together.

For a Pauli on two or three blocks, move an active block to the front and contract that block with the stabilizer bra $h=(1,1,1,-1)$. We have $ht=3-i$ and $hR_Xt=hR_Zt=1+i$. Up to an overall nonzero factor the output is
$$
(3-i)T+\eta(1+i)(Q\otimes S)T,\qquad \eta\in\{+1,-1\},
$$
where $(Q,S)$ is one of $(R_X,I),(R_Z,I),(R_X,R_X),(R_X,R_Z),(R_Z,R_Z)$ after conjugation and interchange. For the positive one-block $R_X$ outcome the first block is proportional to $(1,1)^T\otimes(2,1+i)^T$. Select the first bit, use the second bit as the control of an $X$ on the first bit of each remaining CS copy, then contract that control with $(1,1)$. The output is $2T+(1+i)(R_X\otimes R_X)T$. The eleven target vectors have no three-ray span in the full four-qubit dictionary. The [field argument and controls](#field) justify the exact rank test. [single_pauli.exact_test](single_pauli.py#L114)

The other 54 targets each have intrinsic rank three. In each case the detailed proof in the table shows that three surviving indices cannot be extended to five terms for the full, unmeasured target. This proves the claim about common stabilizers. It also explains why `anchors.cpp` may discard a candidate second column when it finds a common signed Pauli. [pairs::run](anchors.cpp#L453)

### The overlap and the four-term lower bound

For normalized columns $s_i,s_j$, let $W$ be their common unsigned Pauli subspace. Choose a Hermitian lift of each label $w$ and write $\sigma_i(w),\sigma_j(w)$ for its eigenvalues. The Pauli expansions of the two pure projectors and trace orthogonality give
$$
|\langle s_i,s_j\rangle|^2=2^{-6}\sum_{w\in W}\sigma_i(w)\sigma_j(w).
$$
The product of signs is a character of $W$ because changing the lift or multiplying representatives contributes the same sign twice. If it is nontrivial the sum is zero. If it is trivial, every nonzero label in $W$ would give a common signed stabilizer, so $W=\{0\}$ and the squared overlap is $1/64$.

For completeness, any six-qubit stabilizer has 63 nonidentity fixing Paulis. The labels confined to one fixed two-qubit block form an isotropic subspace of dimension at most two and contribute at most three. At least $63-3\cdot3=54$ act on multiple blocks. Choose one fixing a nonzero summand in any decomposition. Its opposite outcome kills that summand but the measured target has rank at least four by the first row. At least five terms were present. This argument also excludes repeated columns or zero coefficients in a shortest putative five-term expression. The existing exact six-term [upper witness](../../bounds/CS-m3-upper-6.json) completes the upper side of the interval. [stabrank_verify.verify_upper](../../verify_challenge/stabrank_verify.py#L316)

<a id="inheritance"></a>

## Stabilizer auxiliary factors and the single-block Z outcomes

Use $t=(1,1,1,i)^T$, $T=t^{\otimes2}$ and physical bits $a,b$ of the measured copy. The argument uses *weighted* four-qubit vectors: the original coefficient is part of the slice and cannot be chosen again for the opposite measurement outcome.

### Finite input about two CS copies

The complete list of shortest triples for $T$ consists of 16 unordered weighted triples, on 48 distinct rays. Each triple contains a point with nonzero entry of modulus $2$ and two full-support vectors whose entries have modulus $1/\sqrt 2$. The 32 full-support rays lie in separate projective Pauli orbits. Write $M=\{2,1/\sqrt 2\}$. The triple enumeration visits all $\binom{36720}{2}=674160840$ dictionary pairs and checks each possible span on the original 16 coordinates. It excludes shorter spans. Each surviving triple has independent columns, so its weights are determined uniquely. The prefix replay matches the ray codes and solves for the weights with Gaussian-rational arithmetic. The complete driver verifies the magnitudes, the 32 distinct orbits and transitivity of the local symmetries on the 16 triples. [two_copy.cpp main](two_copy.cpp#L179) · [matching.recover_deck](matching.py#L211) · [matching.check_table_transport](matching.py#L169) · [matching.check_full_terms](matching.py#L81)

### The inheritance lemma used here

Let $s$ be a pure stabilizer on an auxiliary register and a data register. Fix a computational auxiliary string and keep the unnormalized slice on the data. Any two nonzero slices are related by a data Pauli and a fourth-root phase. To see this, let $n$ be the total number of bits and let the diagonal stabilizers have label dimension $d$. They impose $d$ independent affine parity equations on the support. The map taking a stabilizer label to its $X$ mask has kernel of dimension $d$ and image of dimension $n-d$. Its translations preserve support and act transitively on that affine solution space, since a single orbit already contains $2^{n-d}$ points. Pick one nonzero coordinate in each slice. Some stabilizer translates the first coordinate to the second. On the entire first slice its data action is a fixed signed Pauli up to a fourth root independent of the data coordinate, with the usual data $Z$ signs included in that Pauli. Its fixing equation gives the slice relation. Multiplying the original column by a complex coefficient preserves the relation and the moduli of nonzero entries.

**Lemma.** For the particular target $T$ above, let $|h\rangle$ be a pure stabilizer state on any number of auxiliary qubits and let $\lambda\ne0$. In any three-term stabilizer representation of $\lambda |h\rangle\otimes T$, each term has the same auxiliary factor $|h\rangle$.

Apply an auxiliary Clifford and a common rescaling to make the target $|0^k\rangle T$. In slice $0^k$ all three indices survive since $T$ has rank three. Their weighted slices form one of the 16 triples just described. In any other auxiliary slice their sum is zero. Each companion is zero or a phased Pauli image of its weighted partner. If the point companion is present, its modulus 2 exceeds the combined maximum $2/\sqrt 2$ from the other two columns at that point. It must vanish. Cancellation of two nonzero full companions would identify their projective Pauli orbits. The orbits are distinct, so both companions vanish as well. This holds for every other auxiliary slice. Undoing the Clifford proves the assertion.

In both applications one bit $a$ has already been fixed by postselection and can be removed from every surviving summand. The actual invocations need only $k=1$, with the remaining bit $b$ in $|+\rangle$ or $|1\rangle$. No classification for an arbitrary nonstabilizer data target is assumed.

### Excluding three surviving original indices in a Z outcome

Each signed $Z$-type outcome selects two of the four physical labels. A target-preserving permutation maps the selected pair to $a=0$. With $b$ indexing the two entries, the target rows are $(T,T)$ at $a=0$ and $(T,iT)$ at $a=1$. At least three indices survive the first row since its first cell is $T$. Suppose exactly three survive there and call them $O$. Call the remaining two indices $N$. By the lemma for $|+\rangle_b$, the three rows are individually $(w_j,w_j)$ with $\sum_{j\in O} w_j=T$.

The companion across $a$ of an index in $O$ is zero or a phased Pauli image of its row. A Pauli on $b$ sends $(1,1)$ to a phased $(1,\pm1)$, so each nonzero companion is $(v_j,\pm v_j)$ with nonzero entry modulus belonging to $M$. On row $a=1$, contract $b$ first with $(1,1)$ and then with $(1,-1)$. These stabilizer contractions yield $(1+i)T$ and $(1-i)T$. Each of the three old indices contributes to at most one contraction, with value $2v_j$. Each of the two other indices contributes to at most two. There are at most seven incidences in total, and each target requires at least three. At least one target therefore has exactly three. With only two indices in $N$, one of these three comes from $O$.

For that term every nonzero entry has modulus in $2M=\{4,\sqrt2\}$. In an optimal weighted triple for $(1\pm i)T$ the same entry must have modulus in $\sqrt2 M=\{2\sqrt2,1\}$. The sets are disjoint. This contradiction covers all 18 signed $Z$ outcomes over the three physical blocks. The same finite triple data and the inheritance lemma also enter the [36 low-probability X outcomes](#matching).

<a id="matching"></a>

## Excluding three surviving original indices in the single-block X outcome

Use the weighted-triple classification, the inheritance lemma and $M=\{2,1/\sqrt2\}$ from the [Z proof](#inheritance). After a target-preserving Clifford, a shared positive $X\otimes I$ stabilizer would kill two original terms in the *negative* measurement outcome. Apply the unnormalized Hadamard on bit $a$ of the block. This multiplies all columns by the same overall scale relative to the normalized Clifford. The four cells on bits $a,b$, each an unnormalized four-qubit vector, become

| | $b=0$ | $b=1$ |
|---|---|---|
| $a=0$ (positive) | $2T$ | $(1+i)T$ |
| $a=1$ (negative) | $0$ | $(1-i)T$ |

At least three original indices survive row $a=1$ since its last cell has rank three. Suppose precisely three do, with index set $O$. Denote the other two original indices by $N$. Dropping the fixed bit $a$ leaves $(1-i)|1\rangle_b T$ in this row. Inheritance forces all three weighted slices to have $b=1$. Their weighted data vectors are $1-i$ times an optimal triple for $T$.

If an index in $O$ has a companion in row $a=0$, the slice relation gives a phased Pauli on $b$ and the data. Consequently this companion occupies one $b$ cell and its nonzero moduli lie in $\sqrt2 M$. If the $2T$ cell had only three terms, at least one would come from $O$ and its modulus would also have to lie in $2M$. These sets are disjoint. Hence cell $(0,0)$ contains at least four terms and cell $(0,1)$ at least three. The total upper bound is $3\cdot1+2\cdot2=7$. Equality forces each old index to occur in exactly one positive cell and each index in $N$ to occur in both. The incidences in $(0,0)$ are two from $O$ and two from $N$. Those in $(0,1)$ are one from $O$ and two from $N$.

List the weighted triples in cells $(1,1)$ and $(0,1)$ as $(1-i)(w,p,q)$ and $(1+i)(w',u,v)$, putting the shared old index first in both. The slice relation implies $(1+i)w'=(1-i)P_*w$ for a phased four-qubit Pauli $P_*$. Thus $w,w'$ are in the same orbit under Paulis with all fourth-root phases. The two other old indices contribute to $(0,0)$ by transport across $a$. The two new indices contribute there by transport across $b$ within $a=0$. In particular one must have
$$
2T=(1-i)(Pp+Qq)+(1+i)(Ru+Sv). \tag{1}
$$
Allow each of $P,Q,R,S$ to range independently over the phased Pauli group. This includes every physical assignment.

One target-preserving Clifford can send the first weighted triple to the first enumerated triple. Applying it simultaneously to the second triple and to all four Pauli actions preserves (1). For each shared position $i$ in that first triple, retain exactly the positions $j$ in the full 48-column list with the same phased orbit. There are 16 matches for the point and one for each full-support column. For the two remaining columns of a triple form the sets of sums on each side, including their displayed factors. Each set contains 4,096 vectors. In every one of the 18 cases the set of $2T$ minus the left sums has empty intersection with the right sums. [matching.check_table_transport](matching.py#L169) · [matching.match](matching.py#L51)

The matcher reads all 16 weighted triples, doubles the inputs to clear denominators, and compares the 32 real and imaginary **integer** coordinates, including the same doubling of the target. It also recovers a planted sum through the same set-membership test. The certificate reruns the matcher and checks the SHA-256 fingerprint of all 18 records and tests a planted solution. This proves that three old indices cannot survive the negative branch, including all $3\cdot12=36$ signed instances. The complementary positive outcome was checked by a different four-qubit contraction. [matching.match](matching.py#L51) · [matching.recover_deck](matching.py#L211) · [matching.check_fourth_root_obstruction](matching.py#L114) · [matching.check_full_terms](matching.py#L81)

<a id="gram"></a>

## Selecting a maximal first column

For normalized stabilizer rays $s_j$, put $S=[s_1,\ldots,s_5]$, $G=S^\dagger S$ and $x_j=4096|\langle s_j,\psi\rangle|^2$. Writing $s_j=v_j/\sqrt{N_j}$ with $N_j$ nonzero fourth-root entries in $v_j$, the score is the integer $64|v_j^\dagger V|^2/N_j$. The [pairwise restriction](#pairwise) bounds each off-diagonal Gram entry in modulus by $1/8$. Gershgorin gives $G\succeq I/2$. On the column space of $S$ the nonzero eigenvalues of $SS^\dagger$ are those of $G$. Thus if $\psi$ were in this span, its five fidelities would sum to at least $1/2$ and some fidelity would be at least $1/10$.

Suppose all five scores were at most 424. If two columns are orthogonal, the absolute off-diagonal entries of $G-I$ are bounded entrywise by $1/8$ times the adjacency matrix of $K_5$ with their edge removed. The Perron eigenvector is constant on the two endpoints and on the other three vertices. The quotient matrix has rows $(0,3),(2,2)$ and largest eigenvalue $1+\sqrt7$. Bounding the quadratic form by its entrywise absolute values gives $\lambda_{\min}(G)\ge1-(1+\sqrt7)/8>5\cdot424/4096$, contradicting the sum of the fidelities.

Otherwise every off-diagonal entry has modulus $1/8$. Send the first column to $|0^6\rangle$ by a Clifford. Each other column has amplitude modulus $1/8$ at the origin, so has full support. Rephase to make that entry positive. Their mutual inner products are Gaussian integers divided by 64 with numerator of squared modulus 64. The only possibilities for that numerator are $\pm8,\pm8i$. Thus $H=8G$ has diagonal 8, first off-diagonal row all ones, and six remaining independent phases in $\{1,i,-1,-i\}$. Positive definiteness of $64H-265I$ would give $\lambda_{\min}(G)>265/512=5\cdot424/4096$. Exact principal minors over all 4,096 patterns leave only the six phases all equal to $-1$. Changing the sign of the first column then gives $G=(9I-J)/8$ and $G^{-1}=(8I+2J)/9$, where $J$ is the all-ones matrix. [census.gram_test](census.py#L312) · [census.independent_gram](census.py#L438)

In this gauge $\beta=64S^\dagger\psi$ can be made Gaussian integral by a common phase. Indeed, if the first ray's original support has size $2^k$, take an affine Clifford straightening that support, remove its quadratic phase and apply Hadamards on the $k$ free bits. The decoded target amplitudes lie in $\mathbb Z[i]/(8\sqrt{2^k})$. The four full-support columns have entries in $\{1,i,-1,-i\}/8$ after rephasing. All five $\beta_j$ thus lie in $\mathbb Z[i]/\sqrt{2^k}$. Since $|\beta_j|^2=x_j$ is an integer, the squared norm of each numerator is divisible by $2^k$. Unique factorization at the Gaussian prime $1+i$ makes each numerator divisible by $(1+i)^k$. Multiplying by $\sqrt{2^k}/(1+i)^k$ simultaneously gives the stated integral coordinates.

The range projector $SG^{-1}S^\dagger$ must fix $\psi$, so
$$
8\sum_j|\beta_j|^2+2\left|\sum_j\beta_j\right|^2=9\cdot4096.
$$
Since $\sum x_j\ge2048$, every score is at least $2048-4\cdot424=352$. The complete ray census gives only $360,392,400,416,424$ in this interval and 40 Gaussian integers of the corresponding norms. The ordered enumeration has 17,883,136 tuples after the sum constraint and zero fits. Its independent integer Schur-complement check also reproduces the Gram test. The next attained score above 424 is 464. Consequently a maximal first ray has fidelity at least $464/4096=29/256$. The 418,472 rays passing the $1/10$ threshold form 44 orbits. The stronger threshold leaves 201,896 rays in 32 orbits. [census.census](census.py#L194) · [first::run](anchors.cpp#L204) · [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68) · [census.independent_gram](census.py#L438) [census.target_test](census.py#L328)

<a id="seconds"></a>

## Selecting the second column and covering ordered pairs

Choose a maximal-score normalized first column $s$. Put $P=I-ss^\dagger$, $r=P\psi$, $a=|\langle s,\psi\rangle|^2$ and let $B$ contain the other four proposed columns. The [overlap restriction](#pairwise) and Gershgorin give $B^\dagger B\succeq(5/8)I$ and $\|B^\dagger s\|^2\le4/64$. Subtracting this rank-one correction gives $B^\dagger PB\succeq(9/16)I$. Since $r$ belongs to the range of $PB$ and $Pr=r$, $\|B^\dagger r\|^2\ge(9/16)(1-a)$. Some second column $b$ satisfies $|\langle b,r\rangle|^2\ge9(1-a)/64$.

Let $V=8\psi$, $z_s=v_s^\dagger V$, $z_b=v_b^\dagger V$, $g=v_b^\dagger v_s$, where $v_s,v_b$ are the unnormalized phase columns with support sizes $N_s,N_b$. The preceding necessary condition is
$$
64|N_sz_b-gz_s|^2\ \ge\ 9N_bN_s(64N_s-|z_s|^2).
$$
Put $x=4096a$, $y=4096|\langle b,\psi\rangle|^2$. By the triangle inequality and $|\langle b,s\rangle|\le1/8$, $8\sqrt y\ge3\sqrt{4096-x}-\sqrt x$. The right side is positive and decreasing for $464\le x\le1000$, the observed first-column range. At $x=1000$ the square exceeds $64\cdot286$: $9\cdot4096-8\cdot1000-64\cdot286=10560$ and $10560^2-36\cdot1000\cdot3096=57600>0$. Integrality and maximality give $287\le y\le x$. [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68) · [second::run](anchors.cpp#L274)

The six-qubit census uses a unique reduced row-echelon support basis, coset representative, and quadratic stabilizer phases normalized at the first support point. Over a $k$-dimensional support the $k$ linear coefficients are mod 4 and the binary pair coefficients appear multiplied by 2. The affine-support normal form ranges over all stabilizer rays. Its full count and score histogram are checked two ways. For the target-preserving group, take local $U_\pi$ from the [Pauli proof](#pairwise), permutations of the three blocks and global conjugation followed by the three controlled-$Z$ gates. The $165888=24^3\cdot6\cdot2$ transformations fix $V$ and preserve stabilizer rank. Antiunitaries conjugate the coefficients of the whole equality. Take first-ray orbit representatives and then orbits of second rays under the subgroup fixing each first ray. [census.affine_supports](census.py#L35) · [census.support_orbits](census.py#L71) · [census::run](anchors.cpp#L35)

The raw second pool has 3,699,560 rays with score at least 287. For the 32 first representatives, impose the displayed residual inequality, $y\le x$ and $g=0$ or $64|g|^2=N_bN_s$. This gives 376,001 tagged choices. The proven common-signed-Pauli exclusion removes 102,222 choices. The 273,779 survivors form 13,187 ordered-pair orbits. All threshold equalities and ties for a maximal first are retained. The three remaining columns are unrestricted. The replay reconstructs the stream and its digest and checks each residual on all 64 entries. [second::run](anchors.cpp#L274) · [census.dense_second_stream](census.py#L368) · [pairs::run](anchors.cpp#L453) · [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68)

<a id="field"></a>

## Exact local projections and the finite-field span test

Represent each stabilizer ray by a phase column with entries in $\{0,1,i,-1,-i\}$. Projection onto a signed Pauli eigenspace preserves a stabilizer ray or gives zero. Clifford decoding followed by removing fixed computational bits also has this property. A projected target of rank at least four therefore needs at least four original summands.

### Reduction with arbitrary complex coefficients

Let $A$ have at most three phase columns, $w\in\mathbb Z[i]^d$, and let $p>27$ be prime with $p\equiv1\pmod4$. Choose $\iota^2=-1\bmod p$ and reduce $a+bi$ to $a+b\iota$. If $w\in\mathrm{col}_{\mathbb C}(A)$, then its reduction belongs to the column space over $\mathbb F_p$. Indeed if $A$ has rank $r>0$, some nonzero $r$-minor has squared modulus at most $r^r\le27$ by Hadamard. Its reduction cannot vanish, since that would make its positive integer norm divisible by $p$. All $(r+1)$-minors of $[A\;w]$ vanish over $\mathbb C$ and hence modulo $p$. The reduced ranks of $A$ and $[A\;w]$ are equal to $r$. The zero-rank case is immediate. This proof never reduces unknown complex expansion coefficients.

For $p=65537,\ \iota=256$, let $M=\max_x|w_x|^2$. When $M\le256$ every nonzero minor of order $k\le4$ containing the target has squared modulus at most $k^kM\le65536<p$ (for $M=0$ the conclusion is immediate). Thus even the augmented rank is preserved in both directions under this size condition. The eleven local targets have $M\le20$. For the nine joint-projection targets, the driver checks the primitive Gaussian coordinates before calling the full rank checker. [four_qubit](rank.cpp#L152) · [joint.validate_logical_target](joint.py#L199) · [Reference subgroup generators](witnesses.json) [single_pauli.verify](single_pauli.py#L124)

The three-qubit coefficient sieve uses only the first implication and the ray-only minors of order at most three. It accepts any integer target produced after clearing denominators. A zero target modulo $p$ or a modular span keeps a coefficient pair for further tests. A modular exclusion alone discards it. A size bound on $w$ is unnecessary for this one-sided use. The Python driver checks exact intermediate coordinate bounds and supplies one-, two-, three- and four-term controls. [has_modular_triple](rank.cpp#L241) · [exceptional.controls](exceptional.py#L133) [exceptional.screen](exceptional.py#L140)

### The finite test supplying the Pauli proof

On four qubits the complete Clifford orbit of a computational basis state contains 36,720 phase rays. The four-qubit program includes the one- and two-ray cases. It takes the projective quotient by the nonzero target line. A genuine independent spanning triple gives a collinear triple of the quotient points. An affine chart and projection to three coordinates preserve collinearities, with denominators nonzero and images distinct as checked by the program. It enumerates all unordered pairs and tests every matching direction for an earlier third point in the original 16 coordinates. Dependence of three rays adds no case beyond the shorter spans. A negative three-ray test visits $\binom{36720}{2}=674160840$ pairs. The two-copy target $T=t^{\otimes2}$ is a positive control. A separate exhaustive test on two qubits certifies the rank-four control tensored with a fixed stabilizer bit register. [clifford_orbit](rank.cpp#L59) · [four_qubit](rank.cpp#L152) · [single_pauli.rank_four_control](single_pauli.py#L82)

For the ten multicopy contractions and the one high-probability single-copy contraction in the [pairwise proof](#pairwise), the amplitudes, branch multiplicities, and test results are recorded including their Pauli signs. The nine joint Pauli targets and the five final residual targets use the same four-qubit dictionary. [single_pauli.exact_test](single_pauli.py#L114) · [single_pauli.verify](single_pauli.py#L124) · [two_copy.cpp main](two_copy.cpp#L179) · [exceptional.check](exceptional.py#L164)

<a id="joint"></a>

## Physical replay of the joint-Pauli certificates

Fix one of the 13,187 ordered anchor pairs. For signed commuting independent Paulis $g,h$, the joint projector is $(I+g)(I+h)/4$. The certificate checks on the original six-qubit columns that $g s_1=-s_1$ and $h s_2=-s_2$. It therefore kills both anchors. A Clifford decoder sends the two constraints to fixed outcomes on two bits. Removing them leaves a four-qubit target. Each remaining stabilizer column maps to zero or one stabilizer column. [pairs::run](anchors.cpp#L453) · [joint.kills](joint.py#L155)

The nine reference subgroups are supplied by their signed generator masks. For each one, the driver reconstructs the Clifford decoder and compares the full physical projector against the sum $I+g+h+gh$ before interpreting the sixteen logical amplitudes. The primitive target is checked against the Gaussian-minor bound, then the complete four-qubit rank test excludes every span of three stabilizers. [decoder.decode_branch](decoder.py#L122) · [Reference inputs and witnesses](witnesses.json) · [Finite-field proof](#field) [joint.validate_logical_target](joint.py#L199) · [joint.verify](joint.py#L237)

For each seed, enumerate the $24^3\cdot6\cdot2=165888$ target-preserving transformations and carry all three nonidentity group elements with their signs. Replacing the generator basis of the same signed subgroup does not change its projector since it is the average over the entire subgroup. Antiunitary conjugation preserves this real average and conjugates the coefficients of any putative decomposition. The nine orbits cover 541,728 distinct physical signed subgroups in total. [joint.actual_orbit](joint.py#L84) · [receipts.cpp main](receipts.cpp#L58)

For every regenerated receipt, replay a representative transformation on the physical basis, check all three signed Pauli actions on the 64 physical basis vectors, and verify both anchor annihilations. The 39,558 matrix comparisons and 26,372 eigenvalue checks cover 13,186 ordered-pair representatives. A flipped eigenvalue sign is rejected by the control. Exactly one representative remains, zero-based row 5735. Its physical columns are $A(x)=1$ and $B(x)=(-1)^{k(x)}$, where $k(x)$ counts the two-bit blocks equal to $11$. The final coefficient checks for this pair are described in the [proof guide](#exceptional). [joint.dense_conjugation_matches](joint.py#L126) · [receipts.cpp main](receipts.cpp#L58) · [joint.verify](joint.py#L237)

<a id="exceptional"></a>

## The last ordered pair

Write $k(x)$ for the number of blocks equal to $11$, and $V(x)=i^{k(x)},\ A(x)=1,\ B(x)=(-1)^{k(x)}$. Start with arbitrary $c,d\in\mathbb C$ in $V=cA+dB+R$. A putative five-term expression leaves $R$ in a span of at most three stabilizers. Two specified stabilizer contractions kill $A$ and each gives a two-qubit target $v_j-dw_j$. Every set of at most three two-qubit stabilizers is contained in a hyperplane spanned by three independent dictionary rays. The 60-ray dictionary gives 1,500 such hyperplanes. For each annihilator $n$ with $nw_j\ne0$, the only possible $d$ is $nv_j/nw_j$. In each contraction no annihilator kills both vectors. The two resulting 555-element sets intersect in $D$, of size 356 including zero. [single_pauli.local_stabilizers](single_pauli.py#L65) · [exceptional.hyperplanes](exceptional.py#L11) · [exceptional.constraint](exceptional.py#L68) · [exceptional.initial](exceptional.py#L111)

The antiunitary $J=B K$ (diagonal multiplication by $B$ after complex conjugation) fixes $V$ and interchanges $A,B$. Applying it to the entire equality gives $V=\overline d A+\overline c B+JR$. Thus $\overline c\in D$ and $d\in D$. The Gram bound $G\succeq I/2$ bounds the squared norm of all five normalized coefficients by two. Taking inner products with the two normalized anchors and using Cauchy–Schwarz and the pairwise bound gives
$$
\max\left(\left|c+d/8-(18+26i)/64\right|^2,
          \left|d+c/8-(18-26i)/64\right|^2\right)
\le (3/64)(2-|c|^2-|d|^2).
$$
The optional preliminary single-coefficient inequality in the driver applies the same argument with four other columns and factor $4/64$. All comparisons include equality. Exact rational tests leave the recorded 564 ordered pairs. Each subsequent contraction takes a stabilizer to a stabilizer ray or zero. The finite-field **exclusion** for the three-qubit steps uses only ray minors; each of the final five four-qubit exclusions is checked on its primitive target. [exceptional.make_pairs](exceptional.py#L106) · [has_modular_triple](rank.cpp#L241) · [exceptional.check](exceptional.py#L164) · [Rank-lifting lemma](#field)

For each three-qubit cut the verifier applies the recorded Clifford circuit to the three physical columns $V,A,B$, selects the indicated outcome, clears the coefficient denominators, and tests every residual against the full 1,080-ray dictionary. The surviving counts after the six cuts are 129, 92, 27, 9, 6 and 5. A modular hit is retained, including the zero target. For each of the final five coefficient pairs a supplied four-qubit cut produces a nonzero primitive Gaussian vector. The bound on its largest squared coordinate is checked before testing all 36,720 four-qubit rays. None of the five lies in a span of three. Every contraction used preserves a stabilizer ray or sends it to zero. Hence the original residual cannot have a three-term representation for any of the candidate coefficient pairs. This exhausts row 5735 and completes the lower bound. [cert_cs_cube_lower_six.exceptional_pair](../../verify_challenge/cert_cs_cube_lower_six.py#L158) · [Contraction circuits](witnesses.json)

## Computational dependencies

| Finite statement | Checking functions |
|---|---|
| Six-term upper witness, reconstructed at all 64 coordinates | [stabrank_verify.verify_upper](../../verify_challenge/stabrank_verify.py#L316) |
| 8,136 signed outcomes of rank at least four, 18 single-block $Z$ branches and 36 low-probability $X$ branches | [single_pauli.local_symmetry](single_pauli.py#L36) · [single_pauli.verify](single_pauli.py#L124) |
| All 16 shortest two-copy triples on 48 distinct rays, their weights and the 32 distinct full-support Pauli orbits | [two_copy.cpp main](two_copy.cpp#L179) · [matching.recover_deck](matching.py#L211) · [matching.check_table_transport](matching.py#L169) |
| The 18 compatible weighted positions give zero hits, with a planted positive control | [matching.match](matching.py#L51) · [cert_cs_cube_lower_six.verify](../../verify_challenge/cert_cs_cube_lower_six.py#L191) |
| 315,057,600 six-qubit rays, 418,472 passing the initial threshold and 44 first-ray orbits | [census::run](anchors.cpp#L35) · [first::run](anchors.cpp#L204) · [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68) |
| 4,096 Gram patterns, 40 Gaussian lattice points, 17,883,136 ordered tuples and zero fits. The score cutoff 464 leaves 201,896 rays in 32 orbits | [census.gram_test](census.py#L312) · [census.target_test](census.py#L328) · [census.independent_gram](census.py#L438) · [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68) |
| 3,699,560 rays in the second pool, 376,001 tagged choices, 273,779 survivors of the signed-Pauli filter and 13,187 pair orbits | [second::run](anchors.cpp#L274) · [census.dense_second_stream](census.py#L368) · [pairs::run](anchors.cpp#L453) |
| Four-qubit dictionary of 36,720 rays, the 674,160,840-pair span test and the local positive and negative controls | [clifford_orbit](rank.cpp#L59) · [four_qubit](rank.cpp#L152) · [single_pauli.verify](single_pauli.py#L124) · [single_pauli.rank_four_control](single_pauli.py#L82) |
| Nine reference targets, each checked on the physical projector and excluded from three-ray spans | [decoder.decode_branch](decoder.py#L122) · [joint.validate_logical_target](joint.py#L199) · [joint.verify](joint.py#L237) |
| 541,728 distinct signed subgroups and 13,186 physical exclusions, leaving only row 5735 | [joint.actual_orbit](joint.py#L84) · [receipts.cpp main](receipts.cpp#L58) · [joint.dense_conjugation_matches](joint.py#L126) · [joint.verify](joint.py#L237) |
| 1,500 two-qubit hyperplanes, two sets of 555 allowed values, an intersection of 356 including zero, and 564 candidate coefficient pairs | [exceptional.hyperplanes](exceptional.py#L11) · [exceptional.constraint](exceptional.py#L68) · [exceptional.initial](exceptional.py#L111) · [exceptional.make_pairs](exceptional.py#L106) |
| The three-qubit sieve leaves 129, 92, 27, 9, 6 and 5 pairs. The four-qubit decisions exclude the final five | [exceptional.screen](exceptional.py#L140) · [exceptional.reduced](exceptional.py#L153) · [exceptional.check](exceptional.py#L164) · [cert_cs_cube_lower_six.exceptional_pair](../../verify_challenge/cert_cs_cube_lower_six.py#L158) |

The exact arithmetic and the analytic arguments have separate roles. The phase-vector and integer tests establish finite statements about the complete dictionaries and recorded witnesses. The proofs above show why the original complex five-column equation would have to produce one of the tested possibilities. The matcher includes a planted positive case. The rank test includes a known rank-three target and a separately certified rank-four control. The physical replay also tests a wrong eigenvalue sign. [matching.match](matching.py#L51) · [exceptional.controls](exceptional.py#L133) · [joint.controls](joint.py#L163)

## Reproducing the result

Use Python 3.11 or later, NumPy, SymPy, jsonschema and a C++17 compiler. From the repository root, with Python assertions enabled:

~~~sh
python verify_challenge/validate_bounds.py bounds/CS-m3-lower-6.json bounds/CS-m3-upper-6.json
python verify_challenge/stabrank_verify.py bounds/CS-m3-lower-6.json bounds/CS-m3-upper-6.json
~~~

For the 54-outcome argument alone, the command below enumerates the optimal two-copy triples, solves their weights, performs the Pauli transport tests, prints the 18 matching records, and verifies a planted solution.

~~~sh
python -B verify_challenge/cert_cs_cube_lower_six.py --matching-only
~~~

After reconstructing the pair list, the certificate checks the single-Pauli branches, the joint-Pauli witnesses and the exceptional pair on up to three CPU workers. It waits for all three before reporting the bound. The complete run creates temporary files. To retain its matrices and tables, pass `--work` with an empty directory to the same certificate without `--matching-only`. The only committed witness data are the Clifford cuts for the exceptional pair and the signed generators for the nine reference subgroups. The verifier checks those choices directly against the physical target and the two anchor rays. The certificate checks raw SHA-256 digests for the two-copy triple list, the anchor and pair orbit tables, and the two numerical tables previously distributed together in an archive. For the nine reference subgroups, it hashes canonical JSON containing the generators, primitive targets and rank decisions. The pair selector uses a fixed order on signed generators. The driver checks the digest of the resulting witness table and the digest of its sorted pair identifiers. A pair can admit several witnesses. Each selected witness is verified on the 64 physical basis kets, and the coverage test requires all identifiers except 5735. [cert_cs_cube_lower_six.checked](../../verify_challenge/cert_cs_cube_lower_six.py#L53) · [cert_cs_cube_lower_six.first_and_second](../../verify_challenge/cert_cs_cube_lower_six.py#L68) · [cert_cs_cube_lower_six.verify](../../verify_challenge/cert_cs_cube_lower_six.py#L191) · [joint.verify](joint.py#L237)

The platform verifier runs the certificate with its default 900-second limit. The fork workflow stages a new certificate entry point separately from its research helpers; the reviewed full checkout is needed for the complete calculation. [Upstream submission rules](https://github.com/unitaryfoundation/stabrank/blob/main/CONTRIBUTING.md#keep-the-submission-small)

## Computation and attribution

The discovery ledger records 16 research attempts through the first completed bound (10 unsuccessful, five partial and one successful). The first recorded research run began at 03:38:31 UTC on 30 November 2026 and the first complete verification was recorded at 10:10:52 UTC, about 6.54 elapsed hours including gaps. These counts group internal process launches by research attempt. Local search and replay used an arm64 Mac without a GPU. Aggregate discovery CPU core-hours across all attempts were not metered. The optional numeric discovery CPU entry is omitted for that reason.

Yuchen Liu selected the question and directed the research. OpenAI Codex developed the mathematical reductions, search code and manuscript. The recorded unattended research model was `gpt-6.2-astra`. The code, proof notes and challenge data in this contribution use the repository's Apache-2.0 license.

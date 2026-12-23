# A computer-assisted proof of nine-term optimality for seven copies of H / T

**Claim.** The exact complex stabilizer rank of seven copies of the qubit H-type (equivalently T-type) magic state is nine: $\chi(H^{\otimes 7}) = \chi(T^{\otimes 7}) = 9$. Together with the verified nine-ray upper bound (`bounds/qubit_H-m7-upper-9.json`), this settles the seven-copy cell. The certificate `verify_challenge/cert_qubit_h_m7_rank9.py` replays every prerequisite and finite check from scratch in exact arithmetic.

The contradiction is a count of shared signed checks commuting with parity. The two parity Gram matrices require at least ten, while the allowed reductions admit at most nine.

The key is to reduce the **same six surviving terms twice**. Keeping each term's contributions to both target columns, including their scale and phase, ties the two reductions together. This first eliminates all nondiagonal shared checks that commute with parity. The diagonal checks then give too little overlap to support both parity sectors.

## Earlier exclusions for seven copies

The H and T states differ by a single-qubit Clifford, so their stabilizer ranks agree.

| Rank excluded | Source and implication |
|---|---|
| 4 | `bounds/qubit_H-m7-lower-5.json` transfers the five-copy lower bound of five. |
| 5 | `verify_challenge/cert_qubit_h5_gaussian_base.py` gives six; projecting two sites of a seven-copy decomposition onto zero cannot increase its length. |
| 6 and 7 | `research/h7_h9_bell/proof.md` and `verify_challenge/cert_qubit_h_m7_m9_bell.py` give at least eight, excluding all smaller ranks together. |

The additional exclusion in this document is rank eight.

## Inputs and notation

Put $T=(1,\omega)/\sqrt2$ with $\omega=e^{i\pi/4}$, $t_n=T^{\otimes n}$, and $D_n=Z^{\otimes n}$. Use Gaussian columns $E_n,O_n$ supported on even and odd strings, respectively, with nonzero entries $i^{\lfloor |x|/2\rfloor}$. They span the plane of $t_n,D_nt_n$. A stabilizer span containing $t_n$ contains the plane: the annihilating equations have Gaussian rational coefficients, and one can apply $\omega\mapsto-\omega$ to the unnormalized target in those equations. No restriction on the coefficients of a decomposition is needed.

We use these earlier results, all replayed by `verify_challenge/cert_qubit_h_m7_rank9.py`:

* `verify_challenge/cert_qubit_h5_gaussian_base.py` and `verify_challenge/cert_cat_m7_rank5_exact.py` give $\chi(T^{\otimes5})\ge6$ and rank at least six for each seven-copy cat (either parity column). We also use the **branch classification** from the five-copy certificate: rank at least five in each of nine specified four-qubit projections, and precisely 224 of the 2,423,520 five-qubit rays lack a bad check.
* The five-copy branch enumeration (`t7_branch.py`, `t7_branch.cpp`, `t7_lower.py`) supplies the exhaustive six-ray input described below, including incompatible bases.

The cat certificate treats $E_7$. On any one site the Clifford $J=XS^\dagger$ sends $|x\rangle$ to $(-i)^x|1-x\rangle$. Substitution in the weight formula gives $JE_7=O_7$ and $JO_7=-iE_7$, so the two columns have equal stabilizer rank. We call X and Y equatorial letters.

Assume a stabilizer span of dimension at most eight contains the target. Choose an independent list, padding by computational states to eight if needed. Call its members atoms. A check is a signed Hermitian Pauli fixing an atom. A shared check fixes two atoms. We exclude identity from counts.

No two atoms have the same signed global parity. The projection of the span to either parity has dimension at least six, so the intersection with the opposite parity space has dimension at most two. If two atoms had that parity, their independence would make them a basis of this intersection. They would then span its cat column, which has rank at least six.

No other signed check fixes three atoms. To see this, let $P$ be such a check. Twist individual sites by $C=(X+Y)/\sqrt2$, which fixes T, interchanges X and Y and negates Z. Unless the word is identity or global parity we can arrange unequal letters on two sites. Project onto $-P$, then contract these sites with the singlet acted on by those two letters. Its direct amplitude on TT is nonzero and the translated one vanishes by antisymmetry. Thus at most five stabilizers would span the five-copy target, contradicting $\chi(T^{\otimes 5}) \ge 6$.

Whenever a reduction kills two atoms and maps the plane bijectively to the five-copy plane, the six other images are nonzero and independent. Otherwise at most five would suffice. Furthermore three of the six coefficient rows cannot be proportional. A combination of the target columns killing those rows would lift to a nonzero seven-copy plane vector expressed on at most five atoms, impossible by projecting onto a nonzero cat component. Multiplying a row by a nonzero scalar and changing the common column basis preserve this property.

## At least ten shared checks commute with parity

We use both parity sectors and integrality of their scaled Gram matrices. Let $H$ count shared nonidentity signed checks commuting with $D_7$. For each pair let $h$ be the dimension of its group of these checks. Then $H=\sum_{i<j}(2^{h_{ij}}-1)$ by the no-three rule.

Project into each parity and normalize the nonzero columns. Each Gram matrix $G$ is singular. Expand the opposite cat in the eight atoms and project. At least one mixed atom has a nonzero coefficient and survives. The number of columns $m$ is seven or eight. Define $S=\sum_{i<j}|8G_{ij}|^2$. The trace inequality gives $S\ge32m/(m-1)$. It is an integer since the columns are stabilizers on six logical qubits. For seven columns this gives $S\ge38$.

For eight columns we need to exclude 37. With stabilizer columns normalized on support of size $2^k$ by division by $(1+i)^k$, entries of $8G$ are Gaussian dyadics with squared modulus zero or a nonnegative integer power of two. Hence they are Gaussian integers. At 37, $B=9I-8G$ has eigenvalue nine, trace eight and squared Frobenius norm 82. Its remaining eigenvalues sum to minus one and have squares summing to one. The product of the nonzero remaining eigenvalues is a nonzero integer by the monic integer characteristic polynomial. There is exactly one, equal to minus one. Thus $B$ is a Gram matrix in signature $(1,1)$ of unit positive vectors. The absolute inner products are at least one, with equality exactly on a common line (put one vector at $(1,0)$). The excess of the unordered squared magnitudes over 28 is nine. A partition into lines other than 8 or 7+1 has at least twelve cross pairs. A 7+1 partition gives a multiple of seven because the seven vectors are proportional up to phase. One line gives zero. Thus both sectors need 38.

For a mixed pair each commuting stabilizer subgroup maps isomorphically to its projected stabilizer group in a sector. Common signed logical checks lift with a difference that is a power of the signed sector parity. This exponent is linear with kernel dimension $h$. Thus a nonzero squared scaled overlap is $2^h$ or $2^{h+1}$ by stabilizer projector orthogonality. In the latter case a sign conflict forces zero in the opposite sector. A pure atom permits both lifts in its sole sector, so the nonzero contribution there is at most $2^h$. Summing, $76\le S_++S_-\le2(28+H)$, proving **$H\ge10$**.

## The common five-copy dictionary

Write $[E_5\ O_5]=\sum_i X_i$ where $X_i$ is a ray times its two coefficients. Each summand is invariant under a rescaling of that ray. Represent a basis by its six unordered matrices $8X_i$.

Before either search, `replay_five_and_bell` runs the three five-copy kernels in one temporary directory. `compare_inputs` checks that the nine rank-five lower bounds in `branch_table.txt` match the search schedule and tests `bad` on every signed nonidentity Pauli against the opposite outcome. A local C on a Z site reverses the sign, so both signs use the same table row there. The replay decodes the retained indices in `vocabulary.txt` with the base dictionary, normalizes the first nonzero amplitude to one and compares the full set of 224 rays with `t7_lower.rays()`. It also verifies that none of their stabilizers is bad.

The generator (`t7_peel_profiles.py`) uses two exhaustive sources:

1. Outside the 224-ray vocabulary (`t7_lower.py`) an atom has a bad signed check. Projecting onto the opposite outcome needs at least five terms by the five-copy certificate, so it kills exactly one and leaves an independent basis. The nine branch searches (`t7_branch.py`, `t7_branch.cpp`) enumerate those bases up to physical symmetries and all lifts, giving 27,782 records with multiplicity.
2. An all-vocabulary basis contains five independent rays whose images modulo the target plane have rank four. Indeed every five-subset has this property since no row vanishes. Enumerate these subsets up to symmetry and every stabilizer completion in their six-space. This gives 2,428 records including 772 with an outside completion.

Catalog export (`export_catalog` in `verify_challenge/cert_qubit_h_m7_rank9.py`) recovers Gaussian integer coefficients after scaling by eight, checks their two equations exactly, and tests row proportionality by cross multiplication. The 21,967 nonsparse records expand under adjacent swaps, one local C and global parity. These generate all symmetries used by both sources. In Gaussian phase convention the local operation sends $|x\rangle$ to $(-i)^x|1-x\rangle$ and sends $(E,O)$ to $(O,-iE)$, so the coefficient row maps to $(ib,a)$ for input $(a,b)$. Global parity negates the second column.

Expansion (`t7_slice_base.hpp`) gives **1,792 orbits, 196,672 summands and 1,488,480 bases**. Hashes use exact equality for identification. Each restored basis sums to the required columns. No pair compatibility or pairing pattern is imposed.

## Two diagonal slices

Consider a shared diagonal word of weight $m=1,\ldots,6$. Normalize its sign to negative by C, and write $P$ for the unsigned word. Project onto $+P$. Choose $j$ in its support and $k$ outside. Write $r$ for the other five bits and $q$ for the parity of the $m-1$ remaining support bits. In the projected subspace $j=q$. The two values of $s=j\oplus k$ give the following target columns on $r$.

| Slice | Columns |
|---|---|
| $s=0$ | $i^q [E_5,O_5]$ |
| $s=1$ | $[iO_5,E_5]$ |

The phase $i^q$ is Clifford by computing parity and applying S. Each slice must give a dictionary basis. The two slices of a stabilizer, when both nonzero, differ by a Pauli and a fourth-root phase. Indeed a stabilizer generator flipping the slice bit exists whenever its Z is undetermined. The same multiplier applies to both coefficient columns.

The join (`t7_zslice.cpp`) groups actual summands after the displayed transformations modulo that Pauli action. Translate a nonzero entry to the origin, normalize its unit phase, and fix linear signs by binary elimination on an independent support basis. Different choices of origin differ only by linear signs and a unit phase, since translations along a stabilizer support have that form. Sort six such keys and match equal lists. Every hit has a unique partner and a unique row pairing.

| $m$ | Bases with all six keys available | Matched bases |
|---:|---:|---:|
| 1 | 8,736 | 0 |
| 2 | 1,488,480 | 1,488,480 |
| 3 | 0 | 0 |
| 4 | 1,335,648 | 62,304 |
| 5 | 8,736 | 0 |
| 6 | 1,427,808 | 46,560 |

For $m=2$ the projected target factors as $(|00\rangle+i|11\rangle)\otimes[E_5,O_5]$ on the block and its complement. Taking this product with any dictionary decomposition on the complement realizes every first slice (relabel $k$ as the other block site and apply S there). The unique second slice therefore forces that product term by term. Equivalently the second dictionary basis is the local C image of the first, checked in the code. Write $j,l$ for the block sites. All six projected atoms are fixed by $+X_jY_l$. Under Pauli projection the new stabilizer group is generated by the retained signed check and the old stabilizers commuting with it. Thus each original survivor carried $+X_jY_l$ or its product with $+Z_jZ_l$, namely $+Y_jX_l$. By the no-three rule each signed check covers at most two atoms. Together they cover at most four of the six, a contradiction. Only weights four and six remain diagonal.

## Two anticommuting slices for a nondiagonal check

A nondiagonal check commuting with global parity has $a=2,4,6$ equatorial letters. By C and permutations make them X. Write $b$ for the number of Z letters, so there are $7-a-b$ identities. When $b>0$ either sign reduces to positive. Choose two X sites $j,l$ and a third site $k$ with identity if available and Z otherwise. Put $\delta=0,1$ accordingly, $s=(-1)^\delta$, and let $W$ on the four remaining sites include the global sign. Write the **signed** shared check as $P=X_jX_lD$ with $D=Z_k^\delta W$.

Inside the $-P$ sector consider the following isometries from five qubits. The first uses free sites $k$ and the rest, the second $l$ and the rest.

$$
V_B=(|00\rangle_{jl} I-|11\rangle_{jl}D)(I-iD)/2,\qquad
V_A=(I-P)(s|11\rangle_{jk}-|00\rangle_{jk})/2.
$$

Tensor products with identities on free sites are implicit. These are Clifford encodings. For B use a Bell pair, a controlled Pauli and a Pauli quarter rotation. For A one can start with the indicated Bell state and project onto $-P$ with constant success probability one half. The ranges impose respectively $G=+Z_jZ_l$ and $F=-X_jX_k$ if $\delta=0$, $F=-Y_jY_k$ otherwise. These checks commute with P and anticommute with each other. Direct substitution gives

$$
 V_B^\dagger [E_7,O_7]=[E_5,O_5],\qquad
 V_A^\dagger [E_7,O_7]=(-1+si)[E_5,O_5]/2.
$$

For normalized parity columns the scalars are halved. The ratio is unchanged. Identify the low decoded bits $k,l$ and put $C_W=|0\rangle\langle0|\otimes I+|1\rangle\langle1|\otimes W$. The map between normalized summands is

$$
 M=\frac{2}{-1+si}V_A^\dagger V_B
   =\frac{1+si}{2} C_W(I-iD).
$$

In particular M is Clifford up to scalar phase. `verify_charts` in `verify_challenge/cert_qubit_h_m7_rank9.py` verifies the projectors, both target columns and the map on every input coordinate, including both choices of the third letter whenever available.

For a surviving atom let X be its dictionary summand in B and Y its summand in A. Then exactly one of the following alternatives applies:

* If the projected atom is fixed by G then $Y=MX$.
* Otherwise $Y=MX+LMX$ for a Pauli L including a fourth-root phase.

To justify this, $V_B$ and $FV_B$ parametrize the two G eigenspaces within the sector. In the second case G has both outcomes, so some stabilizer of the projected atom anticommutes with G and interchanges those spaces. It commutes with P because $-P$ also stabilizes the projected atom. Composing that stabilizer with F preserves the B code and therefore acts on its five logical qubits as a Pauli with fourth-root phase. Both components enter the A projection via the same matrix since $V_A^\dagger F=V_A^\dagger$. Conjugate the logical Pauli by M. A purely negative G outcome is impossible because the B term must survive. The additional summand in the second case cannot vanish.

The mixed join (`t7_slice.cpp`) computes all possible Y terms for each X. A stabilizer supported on an affine space with linear part L needs only one shift per coset of L, one sign character per restriction to L, and four phases. This gives 128 translates, plus the fixed choice. Double the formula to avoid fractions. The audit (`t7_pauli_audit.hpp`) independently tests all 4,096 signed translations per X by a linear hash and Walsh transform, comparing full entries on hits. Each adjacency list and each fixed choice must agree. For a B basis choose the row with the fewest candidate basis occurrences, visit every A basis containing a possible match, and try all bijections of the other five rows. This needs no assumption on matching directions.

| Shared representative | Matched basis bijections | G-fixed survivors |
|---|---:|---:|
| $+XXI^5$ (control) | 1,488,480 | 6 |
| $+X^4I^3$ | 256 | 3 |
| $-X^a I^{7-a}$, $a=2,4,6$ | 0 | |
| $+X^6 I$ | 0 | |
| $+X^a Z^b I^{7-a-b}$, $a=2,4,6$ and $1\le b\le7-a$ | 0 | |

For $+XXI^5$, `t7_slice.cpp` checks `hist[6]==sol`, so all six survivors in every match are fixed by $G=+Z_jZ_l$ after projection. The retained check is $-P=-X_jX_l$. Each survivor therefore carried $G$ or $-PG=+Y_jY_l$ before projection. The weight-two diagonal exclusion allows $G$ on at most one atom and the no-three rule allows $+Y_jY_l$ on at most two. This accounts for at most three of the six survivors.

For $+X^4I^3$, `t7_slice.cpp` checks `sol==256` and `hist[3]==sol`. Each of the 256 matches has exactly three G-fixed survivors. By permutation symmetry this holds for every choice of $j,l$ on the block. Each such survivor before projection has either G or $-PG$, since a check after Pauli projection lifts to itself or its product with the retained signed check. The diagonal weight-two result allows G on at most one atom. Thus $-PG$, the positive word changing X to Y on $j,l$, occurs on two survivors. Its pair is disjoint from the original pair. Conjugating back by C gives the same two-letter flip rule for every positive equatorial four-site word.

Consequently all eight words in one even-flip class occur twice, with disjoint pairs at Hamming distance two. The only other distinct words are complements. Each atom is on at most two words and there are 16 incidences, so every atom has a complementary pair. Their product is the same signed Z on the four sites for all atoms (the sign is constant on the flip class). This violates the no-three rule. We have proved that **all H shared checks are diagonal, of weight four or six**.

## Restoring the physical Z checks

From here through the contradiction, every shared group and edge refers only to checks counted in H. A pair may also share checks anticommuting with parity. We do not count or restrict them here.

For every diagonal match obtain the signed diagonal checks from the support of each of the six projected atoms. The two dictionary terms give supports on $(r,s)$, where $s=j\oplus k$. Restore $k=s\oplus q$ **before** computing physical weights. In coordinates $(r,k,j)$ the block mask is $p=64+(2^{m-1}-1)$. Each signed check on $(r,k)$ with mask $z$ lifts to one or both masks $z,z\oplus p$ with the same sign, because the retained block has positive sign.

Support extraction (`t7_zprofile.inc`) computes signs by constancy of each binary character. Physical verification (`t7_zphysical.hpp`) places both slices directly on 128 strings and takes all Walsh sums. This checks both representatives of every mask, including the signs.

Only even masks can lift to weight four or six. For each atom take the nonidentity even subgroup on $(r,k)$. If it was fixed by the positive block, include that block and both versions of every check. Otherwise the original diagonal subgroup is a linear section of the projection. The section selects a power of the block by a linear functional, and enumerating all dot products on $(r,k)$ covers every functional. Odd masks can be ignored in this necessary test.

The lift check (`t7_zgraph.py`) combines six choices, rejecting a repeated weight-two check or a third occurrence of any signed check. For each atom $i$ record its capacity $c_i$, the number of its nonidentity weight-four or weight-six diagonal checks. For each pair record $(x,y)$, the numbers of shared checks of those two weights, respectively. The sum $N$ of $x+y$ over pairs is the number shared among the six survivors. No check can count twice. This gives the following counts after deduplication:

| Block | Distinct projected lists | Lift summaries | Nonzero pair entries with frequencies |
|---|---:|---:|---|
| 4 | 1,578 | 231 | none (50), (1,0) alone (64), (0,1) alone (46), both singles (65), (2,1) alone (6) |
| 6 | 136 | 11 | (3,0) alone (5), (3,0) and (0,1) (6) |

Call the two atoms killed by the original projection A and B. Each check joining a survivor to A or B consumes one unit of capacity. An internal check consumes two. Thus the contribution to H outside the pair AB is at most $\sum c_i-N$.

**Weight six.** Every such projection forces a pair with entry (3,0) among the other six. AB cannot itself share a weight-four check, since peeling it would leave the same six original atoms and no weight-four summary allows (3,0). Two distinct weight-six masks add to weight two, so AB contributes exactly one. The maximum of $\sum c_i-N$ in the eleven summaries is eight. Hence $H\le9$, a contradiction.

**Weight four.** Discard summaries containing a shared weight-six check. Keep unshared weight-six checks in the capacity, which can only overestimate it. The remaining 114 summaries have these properties:

* $N\le1$. Capacities belong to $\{0,1,2,3,5,6,9,11\}$.
* $\sum_i\min(c_i,2)\le6$.
* When $N=0$, $\sum_i\min(c_i,4)\le6$.

Every nontrivial shared group counted in H now has 1, 3 or 7 nonidentity checks. In dimension $d$ all nonzero masks have weight four and each active coordinate is set on half the words, so $4(2^d-1)\le7\cdot2^{d-1}$.

A pair sharing seven checks uses a three-dimensional constant-weight code. Each endpoint has capacity seven or at least twelve. Indeed any additional even check adds a coset of eight words, at most three of which have weight two since their two-site supports must be disjoint. Neither endpoint can therefore survive any other pair's projection. Seven checks alone are insufficient.

If all pairs contribute at most one, choosing any shared check gives $H\le1+1+6=8$. Otherwise choose a pair with three checks. Any disjoint edge is impossible because projecting through it would leave those three checks among its survivors. Hence $N=0$. If one survivor shares three with each endpoint, the triangle has nine and any further edge would be disjoint from a triangle edge. Otherwise each survivor can contribute at most four, giving $H\le3+6=9$. Every case contradicts $H\ge10$. This concludes the proof that $\chi(H^{\otimes 7}) \ge 9$.

## Verification

`verify_charts` and `export_catalog` use NumPy `complex128` for Gaussian integers. Chart products have inner dimension at most 128 and input components bounded by four. Scaled coefficient components are at most 48, reconstruction sums six terms with unit phases or zeros, and cross products and squared moduli have components bounded by $2\cdot48^2$. These integer operations stay well within the exact binary64 range $[-2^{53},2^{53}]$. The checks use exact equality and compare squared magnitudes directly.

Run from the repository root:

```bash
make verify BOUND=bounds/qubit_H-m7-lower-9.json
uv run --extra challenge python verify_challenge/validate_bounds.py bounds/qubit_H-m7-lower-9.json
python verify_challenge/submission_footprint.py origin/main
```

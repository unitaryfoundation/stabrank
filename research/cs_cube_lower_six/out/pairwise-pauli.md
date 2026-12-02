# Pairwise Pauli restriction for an exact five-term decomposition

Put $t=(1,1,1,i)^T$, $T=t^{\otimes 2}$, $V=t^{\otimes 3}$ and $\psi=V/8$. Here $T$ is a four-qubit vector consisting of two controlled-$S$ copies. A term is a scalar times a pure stabilizer ray. The scalar is an arbitrary complex number. Global normalization has no effect on span membership. All counts of surviving terms below refer to original summand indices, before equal projected rays are combined.

**Claim.** If $\psi$ had a five-term decomposition, two distinct summands could not both be fixed by the same nonidentity signed Hermitian Pauli $g$. Every pair of normalized columns would therefore have overlap of modulus $0$ or $1/8$.

## The opposite measurement outcome

If $gs_1=s_1$ and $gs_2=s_2$, the projector $(I-g)/2$ kills both. Each of the three other columns projects to zero or to a stabilizer ray. Indeed, for a nondeterministic Pauli measurement one replaces an anticommuting stabilizer generator by the measured signed Pauli and adjusts the others to commute with it. Fixed stabilizer bras, Clifford operations and removal of a fixed measured bit preserve this property. The proof below shows that at least four original terms must survive every outcome.

There are $2(4^6-1)=8190$ signed nonidentity outcomes. On one two-qubit block let $R_X=X\otimes I$ and $R_Z=Z\otimes I$. For each permutation $\pi$ of the four labels, $U_\pi|j\rangle=t_{\pi(j)}\overline{t_j}|\pi(j)\rangle$ fixes $t$. Each permutation is affine over $\mathbb F_2^2$. The phase is the difference of two point-indicator exponents, with even quadratic coefficient, hence is Clifford. Conjugation uses $P(u,v)=i^{\mathrm{wt}(u\mathbin{\&}v)}X^uZ^v$. The 24 permutations give one signed $R_X$ representative on each of twelve unsigned axes, and both signs on each of the other three axes for $R_Z$. The enumeration records all conjugations with signs. [Local symmetry and rank checks](../code/pauli_branches/verify.py) · [Branch data](pauli-branch-four.json)

| Opposite outcome being tested | Physical outcomes | Reason at least four original terms survive |
|---|---:|---|
| Pauli acts on two or three CS blocks | 8,100 | Four-qubit contraction has rank at least four |
| Positive canonical $R_X$ outcome on one block | 36 | Four-qubit contraction has rank at least four |
| Either $R_Z$ outcome on one block | 18 | [Two-cell proof](two-full-terms-audit.md) |
| Negative canonical $R_X$ outcome on one block | 36 | [Local X proof](local-pauli-visibility-analytic.md) |

The sign of the *common stabilizer* is opposite to the retained measurement outcome. In particular a common positive canonical $R_X$ requires the **negative** $R_X$ calculation in the last row. Block permutations and the $U_\pi$ act on all original columns together.

For a Pauli on two or three blocks, move an active block to the front and contract that block with the stabilizer bra $h=(1,1,1,-1)$. We have $ht=3-i$ and $hR_Xt=hR_Zt=1+i$. Up to an overall nonzero factor the output is
$$
(3-i)T+\eta(1+i)(Q\otimes S)T,\qquad \eta\in\{+1,-1\},
$$
where $(Q,S)$ is one of $(R_X,I),(R_Z,I),(R_X,R_X),(R_X,R_Z),(R_Z,R_Z)$ after conjugation and interchange. For the positive one-block $R_X$ outcome the first block is proportional to $(1,1)^T\otimes(2,1+i)^T$. Select the first bit, use the second bit as the control of an $X$ on the first bit of each remaining CS copy, then contract that control with $(1,1)$. The output is $2T+(1+i)(R_X\otimes R_X)T$. The eleven target vectors have no three-ray span in the full four-qubit dictionary. The [field argument and controls](pauli-branch-four.md) justify the exact rank test.

The other 54 targets each have intrinsic rank three. In each case the detailed proof in the table shows that three surviving indices cannot be extended to five terms for the full, unmeasured target. This proves the claim about common stabilizers. It also explains why `pair_orbits.cpp` may discard a candidate second column when it finds a common signed Pauli. [Filter implementation](../code/pair_orbits.cpp)

## The overlap and the four-term lower bound

For normalized columns $s_i,s_j$, let $W$ be their common unsigned Pauli subspace. Choose a Hermitian lift of each label $w$ and write $\sigma_i(w),\sigma_j(w)$ for its eigenvalues. The Pauli expansions of the two pure projectors and trace orthogonality give
$$
|\langle s_i,s_j\rangle|^2=2^{-6}\sum_{w\in W}\sigma_i(w)\sigma_j(w).
$$
The product of signs is a character of $W$ because changing the lift or multiplying representatives contributes the same sign twice. If it is nontrivial the sum is zero. If it is trivial, every nonzero label in $W$ would give a common signed stabilizer, so $W=\{0\}$ and the squared overlap is $1/64$.

For completeness, any six-qubit stabilizer has 63 nonidentity fixing Paulis. The labels confined to one fixed two-qubit block form an isotropic subspace of dimension at most two and contribute at most three. At least $63-3\cdot3=54$ act on multiple blocks. Choose one fixing a nonzero summand in any decomposition. Its opposite outcome kills that summand but the measured target has rank at least four by the first row. At least five terms were present. This argument also excludes repeated columns or zero coefficients in a shortest putative five-term expression. The existing exact six-term [upper witness](../../../bounds/CS-m3-upper-6.json) completes the upper side of the interval.

# A lower bound of eight for four controlled-S magic states

Let \(v=(1,1,1,i)^T/2\), with the two bits of each copy adjacent, and let \(t=v^{\otimes4}\). We exclude seven or fewer pure eight-qubit stabilizer summands with arbitrary complex coefficients. The nine-term product witness on the board leaves two possibilities at this stage. This certificate uses and reruns the [three-copy lower-six theorem](https://github.com/unitaryfoundation/stabrank/pull/208).

## One measurement and the first two columns

For any nonidentity signed Hermitian Pauli \(P\), select a block on which it has nonidentity component \(Q\) and write \(P=Q\otimes R\). The vectors \(u=Qv\) and \(v\) are independent. A diagonal \(Q\) changes some relative signs. Otherwise it moves the sole imaginary coordinate to another position, with real relative Pauli signs. Choose \(x,y\) with \(u_yv_x-u_xv_y\ne0\). The two-point bra \(b=u_y\langle x|-u_x\langle y|\) is proportional to a stabilizer bra, since its relative phase is a fourth root of unity. It kills \(Qv\) and preserves \(v\). With \(w=v^{\otimes3}\), for either measurement sign,

\[
(b\otimes I)(I\pm P)t/2=(bv)w/2.
\]

Both operations preserve stabilizer rays up to a scalar or zero. Killing any one term of a six-term expansion would leave at most five terms for \(w\). In a seven-term expansion no two rays could share a nonidentity *signed* stabilizer. Otherwise its opposite outcome would have the same effect. For two normalized rays in this situation their overlap is zero if there is a sign conflict on the common unsigned subgroup, by orthogonality of characters. Otherwise only the identity is common and the squared overlap is \(1/256\), by taking the trace of the two Pauli projectors. These arguments allow arbitrary entanglement between copies.

Let \(\mu=1/16\), and let \(S\) have the seven normalized columns. Its Gram matrix is at least \((1-6\mu)I\). If \(t\) is in the span, \(\|S^*t\|^2\ge 5/8\), so the maximal column fidelity \(x\) is at least \(5/56\). Projecting the remaining six columns off this maximal column gives a Gram matrix at least \((1-5\mu-6\mu^2)I=(85/128)I\). Applying the same singular-value argument to the residual target of squared norm \(1-x\), at least one other column \(s\) satisfies

\[
|\langle s,t\rangle|\ge\sqrt{85(1-x)/768}-\sqrt{x}/16.
\]

Use integer scores \(65536|\langle s,t\rangle|^2\). Integrality follows from the affine support of size \(2^k\), canonical fourth-root amplitudes and \(k\le8\). The exact census below gives the global maximum 10000. At \(x=10000/65536\), the decreasing right side squared exceeds \(5205/65536\). This comparison is checked by squaring nonnegative rational numbers. Hence the first and second scores must be at least 5852 and 5206.

## Complete eight-qubit census above the second threshold

Across the cut separating two copies from two copies, the reduced states of each pure stabilizer ray are normalized projectors onto two four-qubit stabilizer codes of equal dimension \(2^k\). This follows by tracing its Pauli projector expansion. Choosing logical Clifford bases in the codes expresses the ray as a maximally entangled stabilizer. Its stabilizer identifies the logical Pauli groups of the two sides via a signed symplectic bijection. Conversely, every logical Clifford (up to phase) gives a distinct maximally entangled ray via its Choi state. Thus one may enumerate the two codes and every logical Clifford. The codes on the two sides are recovered uniquely from the marginal supports.

Reduced row-echelon binary generators and all sign characters enumerate 36,720, 91,800, 21,420, 510 and 1 possible side codes for \(k=0,1,2,3,4\), respectively. If \(p_A,p_B\) are the two probabilities that \(v^{\otimes2}\) lies in the specified side codes (expectations of their projectors), Cauchy–Schwarz gives fidelity at most \(p_Ap_B/2^k\). Their respective maxima are \(100/256,60/128,40/64,24/32,1\). Consequently, \(k=3,4\) cannot reach the second threshold. At smaller \(k\), test all retained code pairs and all 1, 24 or 11,520 logical Clifford lifts. The physical target-preserving permutations \(D\pi D^*\), where \(D=\mathrm{diag}(1,1,1,i)\), and copy permutations reduce equivalent codes. Direct conjugation checks all signed physical Pauli images. The per-sector counts sum to all 41,780,418,451,200 stabilizer rays before filtering. This computes the maximum independently of the Gram argument.

The threshold 5852 retains 371,200 rays, in 18 orbits under the target symmetries including the global antiunitary \((CZ)^{\otimes4}K\). The threshold 5206 retains 1,781,248 physical rays. The code also recomputes every score multiplicity by explicit target-symmetry traversal and compares the four-qubit histogram with a separate affine-support enumeration.

## Two compatible Pauli measurements

We use projectors whose two independent commuting Pauli checks leave a six-logical-qubit target Clifford equivalent to \(w\). A signed stabilizer of a summand that conflicts with a check annihilates that summand. For any logical Pauli, expand its expectation using the four signed terms of the projector and normalize by the projector probability. The quotient of the binary symplectic orthogonal complement by the two checks has 4096 logical Paulis. Physical signs are retained under products. All expectations here use integer products of the one-copy characteristic function and a common integer denominator.

For \(w\) the absolute expectations \(1,1/2,1/4,1/8\) have multiplicities 1, 36, 432 and 1728, respectively. On matches, connect the 36 half-magnitude Paulis by anticommutation. Require three components of size 12. Check that each spans a nondegenerate binary symplectic space of dimension four, that the three mutually orthogonal spaces span all 12 logical Pauli dimensions, and that the three remaining nonidentity labels in each space are mutually commuting and have zero expectation. In the induced two-qubit factors each reduced state has purity \((1+12/4)/4=1\), so the state factors.

On each factor take its three commuting zero labels to diagonal Paulis using a Clifford. Its four computational probabilities are equal. For any nonzero displacement, inverse Walsh transform recovers the four phase ratios from Pauli expectations. The two real kernel factors contribute signed halves to the real part and the two imaginary ones to the imaginary part. Each part belongs to \(\{-1,0,1\}\), and each ratio has modulus one. The phase vector therefore takes fourth-root values up to a common scalar. Write the two-variable phase as \(i^{c+a x+b y+dxy}\). Even \(d\) would give a stabilizer state and contradict the half-magnitude expectations. Odd \(d\) gives a Clifford equivalent of CS, by local phases and CZ. This proves that every projector retained by the test has intrinsic rank six.

The 24 permutations on the four local basis labels, conjugated by \(D\), preserve CS. Signed physical conjugation reduces the 256 local ordered Pauli pairs to 18 unsigned representatives with sign transports. Four-block permutations then give 3212 independent commuting ordered representatives before choosing signs. Exactly 325 of the 12,848 signed records pass. An independent dense C++ calculation constructs all 256 complex Gaussian amplitudes of each projected state and confirms the spectrum decisions. Physical expansion produces 1,195,704 different signed projectors, each accounted for by its six ordered binary generator bases. For a lower-bound exclusion, it suffices that each projector actually used has the stated rank.

## Exhausting the prefixes

For a possible first ray \(a\), reject any other ray having a signed stabilizer \(q\) in the following set. Include every nonidentity signed stabilizer of \(a\). Also include \(q\) if some signed stabilizer \(p\) of \(a\) gives a verified two-check projector with outcomes \(-p,-q\). Each rejection kills both original rays and would leave at most five terms for a rank-six state.

For each of the 18 first orbits check every actual second ray with score between 5206 and the first score. Of 30,191,616 physical ordered pairs, six survive. For each surviving pair, form the set of all signed Pauli labels allowed for every remaining term by *both* anchors. Forget signs and span these labels over \(\mathbb F_2\). The six dimensions are 8, 8, 8, 10, 10 and 10. Any two remaining rays have unsigned eight-dimensional stabilizers inside that space, hence an intersection of dimension at least six. The ratio of their two signs is a character on the intersection, whose kernel has dimension at least five. They thus share a nonidentity signed stabilizer, contradicting the single-measurement lemma. No score was required of any of the last five columns.

The binary field in these computations labels Pauli operators and their commutation only. Fidelity arithmetic, Gaussian amplitudes, signed expectation checks and the span assertion in the opening argument retain their complex meaning. Repeated or dependent terms in a putative solution can first be reduced to an independent expansion of the same or shorter length.

## Run in a full checkout

```sh
python verify_challenge/stabrank_verify.py bounds/CS-m4-lower-8.json
```

Use Python 3.11 or later, NumPy and a C++17 compiler. The certificate recomputes the cube prerequisite and generates the four-copy tables in a fresh temporary directory. The directory includes the previously public cube replay for standalone use. The full-checkout command is necessary for a fork PR whose default CI stages only top-level certificate entry points. The exact local result covers this lower bound. The challenge maintainer reviews the proof and controls before a board update.

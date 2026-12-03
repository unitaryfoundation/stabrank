# A lower bound of seven for four controlled-S magic states

Use complex stabilizer rank, with unrestricted entanglement among the eight qubits. Put \(v=(1,1,1,i)^T/2\). The sole lower-dimensional theorem used here is \(\chi(v^{\otimes3})\ge6\). Its proof and data are included in [PR 208](https://github.com/unitaryfoundation/stabrank/pull/208). Our [new run](calibration-upstream.txt) also checked the upper witnesses at two, three and four copies.

**Separation on one copy.** For each nonidentity two-qubit Hermitian Pauli \(Q\), \(u=Qv\) is not proportional to \(v\). For a diagonal Pauli this follows from full support and the nonconstant signs. A Pauli with nonzero translation swaps the unique imaginary entry with a real entry. On each of the other two entries the ratio of translated to original amplitudes is real up to the same Pauli phase, while at the swapped entry it is imaginary up to that phase. Thus some pair of coordinates \(x,y\) satisfies \(u_yv_x-u_xv_y\ne0\). The bra \(b=u_y\langle x|-u_x\langle y|\) has \(bu=0\) and \(bv\ne0\). The two coordinates form an affine binary line. Their relative phase is a fourth root of unity, so the normalized bra is a stabilizer bra. An affine Clifford sends the line to a free bit and a fixed bit, and a phase gate on the free bit prepares the relative phase.

**Recovery after one measurement.** Factor an arbitrary nonidentity eight-qubit Hermitian Pauli as \(P=Q\otimes R\) at a copy on which \(Q\ne I\), absorbing the global sign in \(R\). For either \(e\in\{-1,1\}\), writing \(w=v^{\otimes3}\) gives

\[
(b\otimes I)\frac{I+eP}{2}(v\otimes w)
=\tfrac12 (bv)w+\tfrac e2(bQv)Rw=\tfrac12(bv)w\ne0 .
\]

A signed Pauli projection and a stabilizer bra are both postselected stabilizer operations. Their composition sends each stabilizer vector, including every entangled input, to a stabilizer vector with a scalar multiplier or to zero. Applying it termwise therefore cannot increase the number of terms.

**Conclusion.** In a hypothetical expansion with at most six nonzero terms choose one term and any one of its nonidentity signed stabilizers. Its opposite outcome kills that term. The recovery formula would express \(w\) with at most five stabilizer terms, contradicting the six-qubit theorem. Hence \(\chi(v^{\otimes4})\ge7\). No bound on the coefficients, phase gauge, or form of the eight-qubit rays enters the proof.

**Necessary condition for seven terms.** Two terms cannot have a common nonidentity signed stabilizer. Its opposite outcome would leave at most five terms. For normalized eight-qubit stabilizer rays with this property the overlap modulus is either 0 or \(1/16\): multiply the two Pauli-projector expansions and take the trace. A sign disagreement cancels the sum by character orthogonality. Without a disagreement there can only be the identity in the common unsigned group. The condition on a possible eight-term expansion is that a nonidentity signed stabilizer can occur in at most two terms.

**General form.** For any nonzero pure \(w\) on \(n\) qubits one has \(\chi(v\otimes w)\ge\chi(w)+1\). A pure stabilizer on \(n+2\) qubits has \(n+2\) independent generators, whereas an isotropic space on the last \(n\) qubits has dimension at most \(n\). Every term thus has a stabilizer that acts nontrivially on the designated two-qubit factor. Use that generator in the same calculation. This generalization makes no assertion of bibliographic priority.

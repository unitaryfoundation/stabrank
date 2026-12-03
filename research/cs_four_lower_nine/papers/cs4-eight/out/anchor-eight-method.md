# Eight-column Gram constraints and exact high-overlap classes

Throughout this note the target is the normalized eight-qubit four-copy CS state and the score of a normalized stabilizer is \(65,536\) times its squared target overlap. Every Pauli has its physical Hermitian sign. The absence of a nonidentity signed Pauli in *three* input stabilizers follows from single-measurement recovery of three copies. In the first section we make the additional restriction that no *pair* shares one.

## No shared signed Pauli between any pair

Write \(\mu=1/16\). The pairwise overlaps are either zero or have modulus \(\mu\). The eight-column Gram is bounded below by \((1-7\mu)I=(9/16)I\). The first score of any solution is therefore at least 4608. Projecting the other seven columns away from a maximal first column gives the Schur lower bound \(1-6\mu-7\mu^2=153/256\). With \(x=F_{\rm first}\), some second column has overlap modulus at least \(\sqrt{153(1-x)/1792}-\sqrt{x}/16\). The global maximum \(10000/65536\) for \(x\) gives integer second score at least 3920.

After two chosen columns, their Gram is at least \((1-\mu)I\). The cross-Gram has squared operator norm at most its squared Frobenius norm \(12\mu^2\). The remaining six-column projected Gram is bounded below by \((1-5\mu-12\mu^2/(1-\mu))I=(51/80)I\). The target's squared projection on the two-column span is at most \(2x/(1-\mu)\), and for any remaining physical column the modulus of its overlap with that target projection is at most \(2\mu\sqrt{x}/(1-\mu)\). The norm of the target residual and the lower spectrum of the projected-column Gram imply there is a third term of squared overlap at least

\[
\left(\sqrt{(51/80)(259/384)/6}-5/96\right)^2 .
\]

Its score is therefore at least 3047. Sharper tests use the complex inner products of the actual prefix.

The [first](anchor-eight-first-orbits.json) and [second](anchor-eight-second-orbits.json) lists contain 74 and 184 target-symmetry orbits, of masses 8,528,512 and 46,190,352. The census includes cross-copy entangled stabilizers. At the first threshold, 13,824 physical states have Schmidt rank eight across the fixed two-versus-two-copy cut. At the second threshold, 1,152 have Schmidt rank sixteen. Dropping those equality and high-entanglement sectors would lose candidates.

To reproduce, run `.venv/bin/python research/problems/cs4-eight/code/anchor_eight.py` and then `.venv/bin/python research/problems/cs4-eight/code/anchor_eight_orbits.py`. For Schmidt index \(k\le2\) the enumeration follows the seven-column method. At \(k=3\) both marginal stabilizer codes must have probability \(3/4\): the next value \(5/8\) gives \((3/4)(5/8)/8 <3920/65536\). There are 24 codes in the single eligible orbit. In the representative measuring X on the low bit, the normalized code input is \(\eta\otimes v\) with \(\eta=(2,1+i)/\sqrt6\), \(v=(1,1,1,i)/2\). At \(k=4\) both local targets are \(v^{\otimes2}\).

For these sectors the normalized Choi identity reduces the fidelity to a Clifford transition probability between the conjugate of one logical input and the other logical target, multiplied by \(9/128\) or \(1/16\), respectively. Each logical Clifford defines the nondegenerate symplectic plane or four-space which receives the first input factor. Fixing a symplectic frame on this subspace and its orthogonal complement leaves exactly two local Clifford choices. For any such split, product-state fidelity with the target is at most its largest reduced eigenvalue. The square of that eigenvalue is at most the reduced purity. Compute this purity using the sum of squared Pauli expectations on the subspace. Of 336 possible one-versus-two-qubit logical splits for \(k=3\), 93 pass the purity screen; of 91,392 ordered two-versus-two-qubit splits for \(k=4\), two pass. The remaining logical transitions all use integer Pauli expectations. The inputs and the output action on each basis X or Z reconstruct each Choi group in the original physical Hilbert space. Every one of 7,250 intermediate seeds passed a separate 256-Pauli target overlap check. Explicit full group traversal agreed with the Schmidt census at every retained score. [Detailed census](anchor-eight-census.json)

## Constraints when some pairs share signed Paulis

Let \(L_i\) be the unsigned eight-dimensional Lagrangian of ray \(i\), and put \(d_{ij}=\dim(L_i\cap L_j)\). A nonzero pair overlap has modulus \(2^{d_{ij}/2}/16\). The physical signs on the common group then agree. For each fixed \(i\), the common signed groups with its other *nonorthogonal* neighbors intersect only in identity, since a triple is forbidden. Hence \(\sum_j(2^{d_{ij}}-1)\le255\) over those neighbors. If every such dimension is at most one, Gershgorin gives a first score of at least 3124. If each is at most two, it gives at least 1024.

For any three Lagrangians let \(h=\dim(L_i\cap L_j\cap L_k)\). Put \(K=L_i\cap L_j\). In \(K^\perp/K\), the images of \(L_i\) and \(L_j\) are complementary paired spaces of dimension \(8-d_{ij}\). The images of \(L_i\cap L_k\) and \(L_j\cap L_k\) are mutually orthogonal because both arise from \(L_k\), so their dimensions sum to at most \(8-d_{ij}\). Subtracting their common kernel of dimension \(h\) twice gives

\[
d_{ij}+d_{jk}+d_{ki}\le8+2h .
\]

If two of the three pairs have nonzero overlaps, signs on a Pauli common to all three agree by transitivity. The triple prohibition forces \(h=0\). Thus the graph of nonzero edges with \(d\ge3\) is triangle-free, and the edges with \(d\ge5\) are disjoint. For a nonorthogonal pair of common dimension \(d\), project onto its signed common code. Each other term projects to zero or has squared projected norm \(2^{-d}\), by the signed-group trace formula and the triple prohibition.

When all three overlaps are nonzero and the three pair dimensions sum to eight, the triangle phase is constrained as well. Project the third ray onto the signed common code of the first pair. It survives with squared norm \(2^{-d_{ij}}\). In the logical code the intersections with the first and second Lagrangians have respective dimensions \(d_{ik},d_{jk}\), occupy disjoint spaces, and sum to the full logical dimension. The normalized projected ray is therefore the joint +1 eigenspace of its two commuting signed intersection groups. Its matrix element between the first and second rays equals their mutual inner product, since the first intersection projector fixes the bra and the second fixes the ket. Restoring the projection norm gives \(\langle i|P_k|j\rangle=2^{-d_{ij}}\langle i|j\rangle\). In particular the three-overlap Bargmann product is positive real.

Those general constraints do not establish the small-coherence hypothesis used for the 74 and 184 orbits. Neither prefix list proves a lower bound of nine.

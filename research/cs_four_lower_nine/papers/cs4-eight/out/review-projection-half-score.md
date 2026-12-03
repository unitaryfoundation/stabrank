# A half-system probability bound for every locally entangled stabilizer

Let \(s\) be any normalized eight-qubit stabilizer state whose reduced state on each of the four two-qubit copies has rank two or four. Write \(e\) for the number of rank-two copies, \(v=(1,1,1,i)/2\), and \(q=65536|\langle s|v^{\otimes4}\rangle|^2\). Then

\[
q\le4096+328e.
\]

This statement holds for every orientation of the rank-two support and for arbitrary intersections of different columns' stabilizer groups. Its proof needs only the one-copy Pauli expectations.

Fix a partition into two halves of two intact copies each. Across this bipartition, the nonzero Schmidt coefficients of \(s\) are all \(2^{-k/2}\), with \(0\le k\le4\). Let \(C_A,C_B\) be the two Schmidt support projectors, and put \(p_A=\langle v^{\otimes2}|C_A|v^{\otimes2}\rangle\) and similarly on \(B\). Cauchy–Schwarz applied to the Schmidt expansion gives

\[
q\le 65536\,2^{-k}p_Ap_B.
\]

The signed group of \(C_A\) has order \(2^r\), where \(r=4-k\). If its two physical copies contain \(a\) rank-two reduced states, the group has exactly \(a\) nonidentity elements supported on a single copy. Indeed, the local stabilizer group on a two-qubit copy of reduced rank \(d\) has order \(4/d\). All other nonidentity elements of the half-group touch both copies. Every nonidentity single-copy Pauli has absolute expectation at most \(1/2\) in \(v\), as direct evaluation of the 15 Paulis shows. Expectations factor on \(v^{\otimes2}\), giving

\[
p_A\le 2^{-r}\left(1+\frac{a}{2}+\frac{2^r-1-a}{4}\right).
\]

For \(k=0\), the half-state is a pure four-qubit stabilizer. Within this half, the ranks of its two constituent copies agree. If they both have rank four, another application of the Schmidt bound gives \(p_A\le1/4\). If both have rank two, each support is a signed Pauli eigenspace with target probability at most \(3/4\), hence \(p_A\le(3/4)^2/2=9/32\). The intermediate case \(a=1\) cannot occur for this pure bipartite half.

| Schmidt index \(k\) | \(p_A\) for \(a=0\) | \(p_A\) for \(a=1\) | \(p_A\) for \(a=2\) |
| --- | --- | --- | --- |
| 0 | \(1/4\) | — | \(9/32\) |
| 1 | \(11/32\) | \(3/8\) | \(13/32\) |
| 2 | \(7/16\) | \(1/2\) | \(9/16\) |
| 3 | \(5/8\) | \(3/4\) | — |
| 4 | \(1\) | — | — |

The dash entries at \(k=3,4\) have more nontrivial one-copy stabilizers than the half-group can contain. Combining two table entries at the same \(k\), with \(a+b=e\), gives the following bounds.

| \(k\) | \(e=0\) | \(e=1\) | \(e=2\) | \(e=3\) | \(e=4\) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | — | 4608 | — | 5184 |
| 1 | 3872 | 4224 | 4608 | 4992 | 5408 |
| 2 | 3136 | 3584 | 4096 | 4608 | 5184 |
| 3 | 3200 | 3840 | 4608 | — | — |
| 4 | 4096 | — | — | — | — |
| Maximum | 4096 | 4224 | 4608 | 4992 | 5408 |

Each maximum is at most \(4096+328e\). In the no-shared-signed-Pauli case the local comparison-matrix argument yields \(\sum_i e_i\le12\) across eight columns, so the upper score sum is at most \(8\cdot4096+12\cdot328=36704\). The global Gram lower bound requires at least \(65536\cdot9/16=36864\). The strict difference is 160.

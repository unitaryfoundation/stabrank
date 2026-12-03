# Every eight-term decomposition has a shared signed stabilizer

Let \(v=(1,1,1,i)/2\) and \(t=v^{\otimes4}\). If eight pure stabilizers span \(t\), two of them share a nonidentity Hermitian Pauli with the same eigenvalue. The argument imposes no condition on their complex coefficients. This necessary condition leaves eight-term decompositions with a shared signed Pauli open.

Suppose the eight signed stabilizer groups are pairwise disjoint away from identity. For distinct normalized columns \(s_i,s_j\), the stabilizer projector trace gives \(|\langle s_i|s_j\rangle|=0\) or \(1/16\). Indeed an unsigned intersection carrying two different characters gives zero, and a nonzero overlap requires a trivial unsigned intersection under the premise. Thus their Gram \(G\) satisfies \(G\succeq(9/16)I\). Write \(z_i=\langle s_i|t\rangle\) and \(q_i=65536|z_i|^2\). Containment gives \(z^\dagger G^{-1} z=1\), hence

\[
\sum_{i=1}^8 q_i\ge65536(9/16)=36864.
\]

## One-copy comparison matrices

Fix one two-qubit copy as the left subsystem. Each normalized column is a map \(M_i:\mathbb C^4\to\mathbb C^{64}\), with matrix elements \((M_i)_{y,x}=s_i(x,y)\). The target map is \(w v^T\) with \(w=v^{\otimes3}\). Let \(u=\bar v\) and \(R=I-|u\rangle\langle u|\). A decomposition of the target gives a linear dependence among \(M_iR\). Its Gram matrix \(H\) has entries

\[
H_{ij}=\operatorname{Tr}(R M_i^\dagger M_j),\qquad
H_{ii}=1-\langle u|D_i|u\rangle/d_i,
\]

where \(D_i\) is the stabilizer support projector of \(M_i^\dagger M_i=D_i/d_i\) and \(d_i\in\{1,2,4\}\). There are 91 such left support codes, comprising 60 rays, 30 signed rank-two Pauli eigenspaces, and the full space.

Let \(C_i=d_iM_iM_i^\dagger\) be the right support projector. The signed stabilizer groups of \(C_i,C_j\) inherit the disjointness premise. Their projector expansions in the six-qubit Pauli basis give \(\operatorname{Tr}(C_i C_j)=0\) or \(d_i d_j/64\). Thus \(X=M_i^\dagger M_j\) is zero or has Hilbert--Schmidt norm \(1/8\). Contracting the tensor of the conjugated first column and the second column with Bell bras on the six right qubits shows that the vectorization of \(S=8X\) is a normalized four-qubit stabilizer ray, up to a scalar of unit modulus. It satisfies

\[
D_i S=S=S D_j,\qquad |\operatorname{Tr}S|=8|\langle s_i|s_j\rangle|\in\{0,1/2\}.
\]

The two local signed groups defining \(D_i,D_j\) are also disjoint away from identity. Maximizing \(|\operatorname{Tr}(RS)|^2/64\) over every four-qubit stabilizer satisfying these necessary conditions gives the exact finite upper table for \(|H_{ij}|^2\). Simultaneously conjugating \(D_i,D_j,S,u\) lets the table use \(v\) in place of \(u\). In a row-major vectorization, a right-hand support generator acts by its transpose. The independent dense calculation checks the two original matrix identities \(PS=S\) and \(SP=S\) directly.

For each support \(D\), retain its category \((d,h)\), with \(h=16\langle u|D|u\rangle/d\). The nine categories are

\[
(1,0),(1,2),(1,4),(1,8),(1,10),\quad
(2,2),(2,4),(2,6),\quad(4,4).
\]

Within each pair of categories take the largest allowed off-diagonal entry, rounding its square root upwards to a multiple of \(10^{-6}\). The diagonal is exactly \(1-h/16\). A real comparison matrix with this diagonal and negatives of the entrywise off-diagonal upper bounds being positive definite implies \(H\) positive definite, by applying its quadratic form to the vector of coefficient moduli. For a category with multiplicity \(n_i\), the zero-sum vectors within that class have positive eigenvalue \(1-h_i/16+b_{ii}\), where \(b_{ii}\) is its same-category upper bound. The remaining quadratic form is obtained by setting the coefficients constant in each category. Its symmetric matrix has diagonal \(n_i[1-h_i/16-(n_i-1)b_{ii}]\) and off-diagonal entries \(-n_i n_j b_{ij}\).

Enumerating the eight-column multiplicities and excluding repetitions beyond the supply of distinct nontrivial support groups gives 12,843 possibilities. Strict positive definiteness rules out 12,839. The four remaining patterns consist of \(k=0,1,2,3\) occurrences of \((2,6)\), with all remaining occurrences \((4,4)\). Thus every column is entangled across this cut. Every rank-two support that occurs has \(\langle u|D|u\rangle=3/4\), and each copy admits at most three rank-two supports.

The first implementation constructs all 36,720 four-qubit signed groups, evaluates all 8,281 ordered support pairs with Gaussian integer arithmetic, and verifies positive row scalings by integer multiplication. The second constructs the 36,720 phase vectors independently from affine binary supports and quadratic phases, evaluates the support equations by dense signed Pauli multiplication, and recomputes positive definiteness by fraction-free integer principal minors. The two implementations agree on the entire exact rational table and on all 12,843 decisions. [Full table and scalings](anchor-cut-gram.json) [Independent checks](anchor-disjoint-eight-check.json)

## Four-copy score comparison

Apply the preceding conclusion to each of the four possible single-copy cuts. Let \(e_i\) count the cuts with rank-two support for the \(i\)th column. Then \(\sum_i e_i\le12\). Every column of the allowed local types satisfies

\[
q_i\le4096+328e_i.
\]

There is an analytic proof for any ray entangled across each single-copy cut. In any fixed partition into two pairs of copies, let \(2^k\) be the stabilizer Schmidt rank, so each four-qubit support code has \(r=4-k\) signed generators. If \(e_A\) of the two copies in the first half have local rank two, exactly \(e_A\) nonidentity Paulis of this group act on a single copy. Every remaining nonidentity element acts on both copies. A nontrivial single-copy Pauli has target expectation at most \(1/2\) in modulus. The support probability therefore satisfies \(p_A\le [1+e_A/2+(2^r-1-e_A)/4]/2^r\), and similarly for \(p_B\). Using the equal Schmidt coefficients gives \(q\le65536p_Ap_B/2^k\). For \(k=0\), the half is a pure stabilizer with equal local ranks four or two. In these cases its squared product-target overlap is at most \(1/4\) or \((3/4)^2/2=9/32\), respectively. Evaluating these four-element cases gives the five bounds \(4096,4224,4608,4992,5408\), each at most \(4096+328e\). [Detailed half-code proof](review-projection-half-score.md)

An independent physical census also checks the affine bound. The [complete census above 3919](anchor-eight-method.md) contains 184 symmetry orbits of total mass 46,190,352, including cross-copy entangled rays of all permitted Schmidt ranks. From each orbit's signed generators, the checker reconstructs a dense 256-component Gaussian integer vector. It recomputes the target fidelity and each reduced density's rank and target expectation. For \(e=0,1,2,3,4\), the resulting upper bounds including the omitted band are \(4096,3919,4608,4304,5408\).

Consequently

\[
\sum_i q_i\le8(4096)+328(12)=36704<36864.
\]

This contradiction proves the stated pair-incidence necessity. Reproduction from the repository root uses

    .venv/bin/python research/problems/cs4-eight/code/anchor_cut_gram.py
    .venv/bin/python research/problems/cs4-eight/code/anchor_cut_gram_check.py

The checker takes its high-fidelity representatives from [the 184-orbit data](anchor-eight-second-orbits.json). The [original input-generation method](anchor-eight-method.md) includes the exact Schmidt and logical Clifford enumeration.

## Wider incidence condition

The same contradiction uses only the two conditions that (a) all distinct physical inner products have modulus at most \(1/16\), and (b) every nontrivial signed Pauli shared by any pair has support meeting all four copies. In fact (b) forces the signed right code subgroups of every single-copy cut to be pairwise disjoint. It forces the signed left code subgroups to be pairwise disjoint as well. The trace and support bounds then follow as above, while (a) gives the trace filter for \(S\) and the global Gram lower bound. In particular every eight-term solution would have either a nonorthogonal pair sharing a signed Pauli or a signed Pauli supported on at most three copies that is shared by a pair.

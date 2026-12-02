# Excluding three surviving original indices in the single-block X outcome

Use the weighted-triple classification, the inheritance lemma and $M=\{2,1/\sqrt2\}$ from the [Z proof](two-full-terms-audit.md). After a target-preserving Clifford, a shared positive $X\otimes I$ stabilizer would kill two original terms in the *negative* measurement outcome. Apply the unnormalized Hadamard on bit $a$ of the block. This multiplies all columns by the same overall scale relative to the normalized Clifford. The four cells on bits $a,b$, each an unnormalized four-qubit vector, become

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

One target-preserving Clifford can send the first weighted triple to the first archived triple. Applying it simultaneously to the second triple and to all four Pauli actions preserves (1). For each shared position $i$ in that first triple, retain exactly the positions $j$ in the full 48-column list with the same phased orbit. There are 16 matches for the point and one for each full-support column. For the two remaining columns of a triple form the sets of sums on each side, including their displayed factors. Each set contains 4,096 vectors. In every one of the 18 cases the set of $2T$ minus the left sums has empty intersection with the right sums.

The matcher reads all 16 weighted triples, doubles the inputs to clear denominators, and compares the 32 real and imaginary **integer** coordinates, including the same doubling of the target. It also recovers a planted sum through the same set-membership test. The certificate reruns the matcher and compares every case with the stored output. This proves that three old indices cannot survive the negative branch, including all $3\cdot12=36$ signed instances. The complementary positive outcome was checked by a different four-qubit contraction. [Matching code](../code/local_pauli_visibility.py) · [18 case records and positive control](local-pauli-visibility.json) · [Weighted triples](double_triples_full.json) · [Phase-identity cross-check](../code/local_pauli_visibility_identities.py) · [Cross-check output](local-pauli-visibility-identities.json)

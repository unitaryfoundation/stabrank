# Eleven terms are necessary at 9 copies

The [7-copy certificate](../../bounds/qubit_H-m7-lower-9.json) gives
$\chi(H^{\otimes 7})\ge 9$. This strengthens the input to the nine-copy step of
[Jonas Helsen's Bell proof](../h7_h9_bell/proof.md).
Use its phase convention and notation with $n=9$ and $K=10$.

If ten terms suffice, discard dependencies and pad with computational basis
states to ten independent normalized stabilizers. Their span contains the
two-dimensional conjugate plane $U_n$ by conjugation over $\mathbb Q(i)$.
Any shared signed check other than identity or global parity would let us
kill two terms and contract to 7 copies with at most eight terms.
The same contradiction applies to the local Bell obstruction since
$K-1=9>4$ signed slots. Thus the squared off-diagonal overlaps are at most
$2^{1-n}$, and each column has expectation of $M^2$ at most $n$.

The interior eigenvalues of $M$ are odd, so $M^2\succeq I+80P_{U_9}$. Each column contributes at most $(9-1)/80=1/10$ to the plane mass.
Summing gives at most one. But the same centered Gram estimate gives

$$
\operatorname{Tr}(P_{U_n}SS^\dagger)
\ge 2-\sqrt{2(K-2)(K-1)2^{1-n}}
=2-\sqrt{9/16} > 1.
$$

The squared gap is $1-9/16=7/16$. This contradiction excludes all ranks through ten.
The [certificate](../../verify_challenge/cert_qubit_h_m9_rank11.py) replays the base,
checks the local identities and evaluates the inequality with rational arithmetic.

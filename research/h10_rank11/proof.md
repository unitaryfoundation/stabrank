# Eleven terms are necessary at 10 copies

The [8-copy certificate](../../bounds/qubit_H-m8-lower-9.json) gives
$\chi(H^{\otimes 8})\ge 9$. We extend to even size the argument in
[Jonas Helsen's Bell proof](../h7_h9_bell/proof.md).
Use its phase convention and notation with $n=10$ and $K=10$.

If ten terms suffice, discard dependencies and pad with computational basis
states to ten independent normalized stabilizers. Their span contains the
two-dimensional conjugate plane $U_n$ by conjugation over $\mathbb Q(i)$.
Any shared signed check other than identity or global parity would let us
kill two terms and contract to 8 copies with at most eight terms.
The same contradiction applies to the local Bell obstruction since
$K-1=9>4$ signed slots. Neither contraction uses odd parity of the qubit count. A nonconstant Pauli word has two different letters, and twisting one site makes a constant X or Y word nonconstant.
Thus the squared off-diagonal overlaps are at most
$2^{1-n}$, and each column has expectation of $M^2$ at most $n$.

The interior spectrum of $M$ now includes zero at weight five. Use $M^2\succeq 100P_{U_{10}}$ instead of the odd-size estimate. Each column contributes at most $10/100=1/10$ to the plane mass.
Summing gives at most one. But the same centered Gram estimate gives

$$
\operatorname{Tr}(P_{U_n}SS^\dagger)
\ge 2-\sqrt{2(K-2)(K-1)2^{1-n}}
=2-\sqrt{9/32} > 1.
$$

The squared gap is $1-9/32=23/32$. This contradiction excludes all ranks through ten.
The [certificate](../../verify_challenge/cert_qubit_h_m10_rank11.py) replays the base,
checks the local identities and evaluates the inequality with rational arithmetic.

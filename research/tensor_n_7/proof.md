# A 28-term upper bound for N at 7 copies

Write $w=e^{2\pi i/3}$. Let $d$ count coordinates equal to 2 in a triple. The unnormalized local vector is $(1,1,-2)^T$, so the triple amplitude is $(-2)^d$. For $b=0,1,2$ set
$$
A_b=\tfrac13\sum_{d=0}^{2} a_d w^{-bd},\qquad (a_0,a_1,a_2)=(1,-2,4).
$$
Then $\sum_b A_b w^{bd}=a_{d\bmod3}$. Correct the value at $d=3$ by adding $-9$ times the point at $(2,2,2)$. The phases $w^{bd}$ are quadratic because $[x=2]=2x^2+x$ in $\mathbb F_3$. Dividing by $6^{3/2}$ restores the unit target. The three full-support phase coefficients acquire an additional $\sqrt{27}$ for the column normalization, and the point coefficient needs no such factor. These are the four rays of `research/constructions/data/N_m3_rank4.json`.

For the four-site factor we use the seven-term construction of Labib and Russo recorded at [four copies](../../bounds/N-m4-upper-7.json). Here is an explicit check. Write $a_j=[x_j=2]$ in site order $0,1,2,3$, $u=\sqrt3\,w/4$, $v=(3+i\sqrt3)/8$. A row with fixed set $J$ denotes the normalized stabilizer with $x_j=2$ for $j\in J$ and the indicated power of $w$ on that flat.

| $J$ | Exponent | Coefficient |
|---|---|---|
| $\{1\}$ | $2a_0+a_2+2a_3$ | $u$ |
| $\varnothing$ | $2a_0+2a_1+a_2+a_3$ | $v$ |
| $\{0,3\}$ | $a_1+a_2$ | $v$ |
| $\{2,3\}$ | $2a_0+a_1$ | $v$ |
| $\{0\}$ | $2a_1+2a_2+a_3$ | $u$ |
| $\{1,2\}$ | $a_0+2a_3$ | $v$ |
| $\varnothing$ | $0$ | $w^2/4$ |

To check the identity multiply by 36. A row contributes zero if any required bit is zero, and otherwise $36c\,w^e/3^{(4-|J|)/2}$ for the given coefficient and exponent. Substituting $w^2=-1-w$ gives, in lexicographic bit order,
$$
(1,-2,-2,4,-2,4,4,-8,-2,4,4,-8,4,-8,-8,16).
$$
These are exactly $(-2)^{\sum_j a_j}$.

## Passing to the full witness

The decomposition uses a four-term triple and a seven-term four-copy block. For factors with affine data $(x_0,W,Q,l)$, concatenate the offsets and linear phases and take the block diagonal sum of the row and phase matrices. This gives an affine support of dimension equal to the sum of the factor dimensions. Each block has independent rows, so the combined map is injective. The phases add modulo three. The normalizing factors $3^{-k/2}$ and the displayed coefficients multiply. Distributing the tensor product therefore gives 28 stabilizer states with exactly the coefficients in [the bound](../../bounds/N-m7-upper-28.json).

The functions `stabilizer_vector` and `verify_upper` in `verify_challenge/stabrank_verify.py` check all 2187 coordinates of the full witness. Run `python verify_challenge/stabrank_verify.py bounds/N-m7-upper-28.json`. The proof above uses exact identities. It requires no sign decision about a small residual and asserts no optimality.

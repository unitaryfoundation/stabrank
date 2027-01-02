# A 64-term upper bound for H3 at 9 copies

Write $w=e^{2\pi i/3}$. Let $d$ count nonzero coordinates in a triple. The unnormalized local vector is $(z,1,1)^T$ with $z=1+\sqrt3$, so the triple amplitude is $z^{3-d}$. For $b=0,1,2$ set
$$
A_b=\tfrac13\sum_{d=0}^{2} a_d w^{-bd},\qquad (a_0,a_1,a_2)=(1,z^2,z).
$$
Then $\sum_b A_b w^{bd}=a_{d\bmod3}$. Correct the origin by adding $z^3-1$ times the point at $(0,0,0)$. The phases $w^{bd}$ are quadratic because $[x\ne0]=x^2$ in $\mathbb F_3$. Dividing by $(6+2\sqrt3)^{3/2}$ restores the unit target. The three full-support phase coefficients acquire an additional $\sqrt{27}$ for the column normalization, and the point coefficient needs no such factor. These are the four rays of `research/constructions/data/H3_m3_rank4.json`.

## Passing to the full witness

The decomposition uses three four-term triples. For factors with affine data $(x_0,W,Q,l)$, concatenate the offsets and linear phases and take the block diagonal sum of the row and phase matrices. This gives an affine support of dimension equal to the sum of the factor dimensions. Each block has independent rows, so the combined map is injective. The phases add modulo three. The normalizing factors $3^{-k/2}$ and the displayed coefficients multiply. Distributing the tensor product therefore gives 64 stabilizer states with exactly the coefficients in [the bound](../../bounds/H3-m9-upper-64.json).

The functions `stabilizer_vector` and `verify_upper` in `verify_challenge/stabrank_verify.py` check all 19683 coordinates of the full witness. Run `python verify_challenge/stabrank_verify.py bounds/H3-m9-upper-64.json`. The proof above uses exact identities. It requires no sign decision about a small residual and asserts no optimality.

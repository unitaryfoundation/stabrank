# A sparse 32-term witness for $S^{\otimes 10}$

Let $f=(0,1,-1)^T/\sqrt2$. For $s=1,2$ define the unit stabilizer
$$
L_s=\frac1{\sqrt3}\sum_{x\in\mathbb F_3}|x,sx\rangle.
$$
Then $f\otimes f=\sqrt3(L_1-L_2)/2$. The terms cancel at the origin and elsewhere give the four nonzero entries $+1/2,-1/2,-1/2,+1/2$ at $(1,1),(1,2),(2,1),(2,2)$.

Use this identity on 5 disjoint pairs. Each witness row is a direction $(1,s)$ on just its own pair. The first coordinate of each pair recovers its parameter, so the support map is injective. The phase is zero. Each column has support size $3^{5}$, and its coefficient is
$$
(-1)^h\sqrt{3^{5}/2^{10}},
$$
where $h$ counts choices of 2 including any unpaired site. There are exactly 32 choices. Tensoring the two-site equality proves the identity on the whole computational basis, including strings with zeros.

The [witness](../../bounds/S-m10-upper-32.json) can be checked with `python verify_challenge/stabrank_verify.py bounds/S-m10-upper-32.json`. The functions `stabilizer_vector` and `verify_upper` rebuild all columns, check injectivity and compare all 59049 amplitudes. This gives an upper bound only.

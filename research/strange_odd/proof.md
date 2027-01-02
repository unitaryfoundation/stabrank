# Lower bounds for odd powers of the Strange state

Let $f=(0,1,-1)^T/\sqrt2$ and $t_n=f^{\otimes n}$. For $n=3,5,7,9$ we show that $\chi(t_n)\ge n+1$. The same lower bound holds for $t_{n+1}$ because the last-site bra $\langle 1|$ sends it to $t_n/\sqrt2$. Our argument allows entanglement across all sites and arbitrary complex coefficients. The [certificate](../../verify_challenge/cert_strange_odd.py) uses no stored enumeration.

## Local operations

Write $X|j\rangle=|j+1\rangle$ and $Z|j\rangle=w^j|j\rangle$ with $w^2+w+1=0$. A check is a Pauli including its scalar phase that fixes a column. Each stabilizer has $3^n$ checks, one for each label in an $n$-dimensional isotropic space. A Pauli eigenspace projection sends a stabilizer to zero or an unnormalized stabilizer. Indeed if the measured label is present, the outcome either keeps or kills the state. Otherwise the commuting checks have codimension one and the measured label completes them to a maximal commuting set. A computational bra is such a measurement followed by deletion of a fixed coordinate. In the affine-support description these operations on a coordinate restrict a quadratic phase to an affine section.

The Fourier transform with entries $w^{jk}/\sqrt3$ and the diagonal shears with entries $w^{h j^2}$ preserve the ray of $f$. Their actions on $X^a Z^b$ labels are $(-b,a)$ and $(a,b+2ha)$ up to phase. They act transitively on the eight nonzero labels. The function `local_facts` checks this orbit, the actions on the target and the contractions below in the integral basis $1,w$.

## Losing two columns

Suppose $K\le n$ normalized stabilizers span $t_n$, where $n$ is odd and $\chi(t_{n-2})\ge n-1$. Two columns cannot share a nonidentity check.

* For support one, put the label in the $Z$ direction by the local operations. At least one of the bright outcomes 1 and 2 kills both columns. Take it and contract any further site with $\langle 1|$.
* Otherwise, put two of its letters in the $X$ direction. Write the resulting check as $P$. Apply $(I+wP+w^2P^2)/3$, then take the bra $\langle 1,2|$ on those two sites. The projector kills both columns. The three local amplitudes before the projector coefficients are $-1/2,0,0$ because the two translations hit the zero entry at different shifts. Thus the image of the target is $-t_{n-2}/6$ up to the phase of the initial local transformations.

Either map leaves at most $K-2<n-1$ terms. For any two different columns, a common nonzero unsigned label would now have to carry different eigenvalues, making them orthogonal. If their label spaces intersect trivially, their squared overlap is $3^{-n}$ by expanding each rank-one projector as $3^{-n}$ times the sum of its checks and taking the trace. In particular every off-diagonal overlap has modulus at most $3^{-n/2}$.

## An overlap bound for a single column

Let $F_n$ bound the squared overlap of a unit stabilizer with $t_n$. Measuring a coordinate gives a uniform marginal on one point or all three, by uniformity on an affine space. One-site stabilizers are eigenstates of nontrivial Paulis, so transitivity gives $F_1=1/2$. Conditioning on the first coordinate in a stabilizer gives a normalized stabilizer at each occupied point. The triangle inequality gives $F_n\le(2/3)F_{n-1}$ for the optimum: the one-point case has factor at most $1/2$ and the three-point case has factor $(2/\sqrt6)^2$. In particular $F_2\le1/3$.

There is a useful saving at three sites. The check space has dimension three whereas its restriction to the last site has dimension at most two. A nonidentity check therefore acts on at most the first two sites. At weight one the column factors off a one-site stabilizer, giving fidelity at most $F_1F_2\le1/6$. At weight two rotate both labels to $Z$. The marginal on the pair is uniform on a point or all of the line $x+y=q$ for some $q$. If $d$ points are occupied, at most $b=\min(d,2)$ are bright. Each normalized conditional column on the third site has squared overlap at most $1/2$. The total squared overlap is at most $b^2/(8d)\le1/6$. The function `fidelity_at_three` checks both cases and all the line sections. Hence we can use
$$
F_n=\tfrac16(2/3)^{n-3}\qquad(n\ge3)
$$
as an upper bound.

## Gram contradiction

The induction starts at $\chi(t_1)=2$ because an affine support cannot have size two. With $V$ the matrix of the $K$ columns, the least eigenvalue of $V^*V$ is at least $1-(K-1)3^{-n/2}$ by the row sum bound. The same lower bound holds for $VV^*$ on its range, which contains $t_n$. Consequently
$$
1-(n-1)3^{-n/2}\le \langle t_n,VV^*t_n\rangle\le nF_n .
$$
The function `odd_steps` checks $1-nF_n>0$ and the following strictly positive differences in rational arithmetic. Each contradicts this inequality and supplies the next induction hypothesis.

| $n$ | $F_n$ | $(1-nF_n)^2-(n-1)^2/3^n$ |
|---:|---:|---:|
| 3 | $1/6$ | $11/108$ |
| 5 | $2/27$ | $241/729$ |
| 7 | $8/243$ | $33997/59049$ |
| 9 | $32/2187$ | $44329/59049$ |

Run `python verify_challenge/cert_strange_odd.py` from the repository root.

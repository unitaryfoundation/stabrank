# Exact stabilizer ranks $\chi(\mathrm{CCZ}) = 2$ and $\chi(\mathrm{CCZ}^{\otimes 2}) = 4$

We prove the exact lower bounds $\chi(|\mathrm{CCZ}\rangle) \ge 2$ and $\chi(|\mathrm{CCZ}\rangle^{\otimes 2}) \ge 4$ for the three-qubit controlled-controlled-$Z$ magic state
$$
|\mathrm{CCZ}\rangle = \mathrm{CCZ}|{+}{+}{+}\rangle = 8^{-1/2}\sum_{a,b,c \in \mathbb{F}_2} (-1)^{abc}|abc\rangle.
$$
Combined with the explicit tensor-power decompositions of $|\mathrm{CCZ}\rangle = |{+}{+}{+}\rangle - 2^{-1/2}|111\rangle$ in `bounds/CCZ-m1-upper-2.json` and `bounds/CCZ-m2-upper-4.json` (and the eight-term product witness in `bounds/CCZ-m3-upper-8.json`), this settles $\chi(\mathrm{CCZ}) = 2$ and $\chi(\mathrm{CCZ}^{\otimes 2}) = 4$.

Every finite step is verified from scratch in exact integer and Gaussian-integer ($\mathbb{Z}[i]$) arithmetic by `verify_challenge/cert_ccz_m1_m2_lower.py` with no floating-point margins and no stored data.

Reference: Dev D. Goyal, *Exact stabilizer ranks of the ten-qubit magic cat and three CCZ states*, Zenodo [10.5281/zenodo.25143695](https://doi.org/10.5281/zenodo.25143695), Appendix F.1–F.2.

## 1. Bit-flipped target convention

Applying the local Clifford operator $X^{\otimes 3}$ to each three-qubit block moves the unique negative amplitude from $|111\rangle$ to $|000\rangle$ while preserving stabilizer states and stabilizer rank. Removing the positive normalization factors $2^{-3/2}$ and $2^{-3}$ yields the exact integer targets
$$
f(x) = (-1)^{[x=0]} \quad (x \in \mathbb{F}_2^3), \qquad
F_2(x_1, x_2) = f(x_1)\,f(x_2) \quad (x_1, x_2 \in \mathbb{F}_2^3).
$$
`cert_ccz_m1_m2_lower.py:_check_targets` confirms entry-by-entry that `stabrank_verify.target_vector("CCZ", 1)` and `target_vector("CCZ", 2)` match $2^{-3/2} X^{\otimes 3} f$ and $2^{-3} X^{\otimes 6} F_2$.

## 2. Single-copy lower bound: $\chi(\mathrm{CCZ}) \ge 2$

A three-qubit stabilizer ray has support an affine subspace of $\mathbb{F}_2^3$ of dimension $k \in \{0, 1, 2, 3\}$ and phase $i^{\ell(y)}(-1)^{Q(y)}$ with $\ell \in (\mathbb{Z}/4\mathbb{Z})^k$ and strictly upper-triangular $Q \in \mathbb{F}_2^{k \times k}$. There are $8$ points, $28$ lines, $14$ planes, and $1$ full space, giving $8 \cdot 1 + 28 \cdot 4 + 14 \cdot 32 + 1 \cdot 512 = 1{,}080 = 2^3(2+1)(4+1)(8+1)$ distinct rays.

`_verify_m1_lower` enumerates all 1,080 rays explicitly over $\mathbb{Z}[i]$, verifies that they are pairwise distinct up to global phase, and maps each ray $y$ to $(y_j + y_0)_{1 \le j \le 7}$, whose kernel is precisely $\mathbb{C} f$. None of the 1,080 images vanishes, so $|\mathrm{CCZ}\rangle$ is not a stabilizer state and $\chi(\mathrm{CCZ}) \ge 2$. As positive controls, `_verify_m1_lower` confirms that $|{+}{+}{+}\rangle$ belongs to the 1,080-ray dictionary and that canonicalizing the quotient images recovers all 15 exact two-term decompositions of $f$ (7 with support sizes $(4, 4)$ and 8 with support sizes $(1, 8)$).

## 3. Two-copy lower bound: $\chi(\mathrm{CCZ}^{\otimes 2}) \ge 4$

Assume for contradiction that $F_2 = c_1 s_1 + c_2 s_2 + c_3 s_3$ for three six-qubit stabilizer states $s_1, s_2, s_3$.

### Local Clifford symmetries of $|\mathrm{CCZ}\rangle$

For any invertible linear map $A \in \mathrm{GL}(3, \mathbb{F}_2)$ and translation $t \in \mathbb{F}_2^3$, consider the signed permutation operator
$$
U_{A,t}|x\rangle = (-1)^{[x=0] + [Ax \oplus t = 0]} |Ax \oplus t\rangle.
$$
Clearly $U_{A,t} f = f$. Because the cubic monomials of the degree-3 indicator polynomials $[x = 0]$ and $[x = A^{-1} t]$ coincide and cancel modulo $2$, the sign exponent $[x = 0] + [Ax \oplus t = 0]$ is a quadratic Boolean polynomial on $\mathbb{F}_2^3$, so $U_{A,t}$ is an exact three-qubit Clifford unitary. `_verify_local_ccz_clifford_symmetries` directly checks all $168 \cdot 8 = 1{,}344$ maps on all 8 basis vectors, confirming that every $U_{A,t}$ fixes $f$, conjugates every three-qubit Pauli $P(h, z)$ to a signed three-qubit Pauli $\pm P(Ah, w)$, and maps all 63 non-identity unsigned three-qubit Paulis into the three canonical representatives $X_0$ (`1`), $Z_0$ (`8`), and $Y_0$ (`9`).

On two copies, tensor products $U_{A_1, t_1} \otimes U_{A_2, t_2}$ fix $F_2$ and reduce all $2(63^2 - 7^2) = 7{,}840$ signed six-qubit Paulis that act nontrivially on both blocks with at least one flip to the $16$ signed canonical representatives `(a, b, s)` with `(a, b) in {X_0, Z_0, Y_0}^2 \ {(Z_0, Z_0)}` and `s in {+1, -1}` (verified directly by `_verify_local_ccz_clifford_symmetries`).

### Exclusion of all 7,840 non-diagonal cross-block checks

Suppose any term $s_i$ in a three-term expansion of $F_2$ has a signed check $p$ among these 7,840 operators. Conjugating by the local Clifford symmetry maps $p$ to one of the 16 canonical representatives while fixing $F_2$. Applying the opposite projector $\Pi_{-p} = (I - p)/2$ annihilates $s_i$ and decodes to a five-qubit vector $v$ with $\chi(v) \le 2$.

If $v = u_1 + u_2$ is a sum of at most two five-qubit stabilizer terms, then for every one of the $2^5 - 1 = 31$ non-identity signed checks $q$ in the stabilizer group of $u_1$, the opposite projection $\Pi_{-q} v = \Pi_{-q} u_2$ decodes on four qubits to either $0$ or a single four-qubit stabilizer ray. For each of the 16 canonical representatives $p$, `_verify_m2_lower` decodes $v$ exactly over $\mathbb{Z}[i]$ and tests all $2(2^{10} - 1) = 2{,}046$ non-identity signed five-qubit Paulis $q$, checking each four-qubit opposite branch by both the affine-support/quadratic-phase test (`_is_stabilizer4_fast`) and the independent 16-eigenlabel Pauli test (`_is_stabilizer4_by_paulis`). Every representative passes at most $21 < 31$ signed checks (whereas the positive control on a known rank-2 five-qubit state passes $\ge 31$ checks). Hence no term $s_i$ carries any of the 7,840 checks.

### Diagonal-only subgroup contradiction

In any six-qubit stabilizer group $S$ of order $64$, the subgroup acting trivially on the first three-qubit block restricts to an isotropic subspace on the second block and therefore has order at most $2^3 = 8$; symmetrically, at most $8$ elements act trivially on the second block. Since these two subgroups intersect at $\{I\}$, at most $8 + 8 - 1 = 15$ elements of $S$ act trivially on either block. The remaining at least $64 - 15 = 49$ elements act nontrivially on both blocks and, by the exclusion above, must all be diagonal ($Z$-type). Because the diagonal subgroup of $S$ has order a power of $2$ and at least $49$, its order must be $64$. Every term $s_i$ is therefore a computational basis state of support size $1$. Three computational basis states cover at most $3 < 64$ nonzero amplitudes of $F_2$, a contradiction. Thus $\chi(\mathrm{CCZ}^{\otimes 2}) \ge 4$.

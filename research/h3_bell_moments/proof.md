# Three-copy Bell contractions and Galois second moments for the qutrit $H_3$ orbit

We prove that the exact stabilizer rank of the qutrit Hadamard eigenstate $|H_3\rangle = \frac{1}{\sqrt{6+2\sqrt{3}}}((1+\sqrt{3})|0\rangle + |1\rangle + |2\rangle)$ satisfies
\[
 \chi(|H_3\rangle^{\otimes 7}) \ge 7, \qquad \chi(|H_3\rangle^{\otimes 8}) \ge 7, \qquad \chi(|H_3\rangle^{\otimes 9}) \ge 8, \qquad \chi(|H_3\rangle^{\otimes 10}) \ge 9.
\]
Run `python verify_challenge/cert_h3_bell_moments.py` to replay the exact bases $\chi(|H_3\rangle^{\otimes 3}) \ge 4$ and $\chi(|H_3\rangle^{\otimes 4}) \ge 5$ (`verify_challenge/cert_h3_m4_to_m6_rank5_exact.py`) and verify every three-qutrit contraction, coisotropic obstruction over $\mathbb{F}_3^6$, matching bound, and rational Gram inequality in exact $\mathbb{Z}[\omega_3]$ arithmetic (~20 seconds, zero floating-point operations).

## 1. Galois endpoints and the Hermitian operator $H_{\mathrm{op}}$

Let $\omega = e^{2\pi i/3}$ and let $F_{xy} = \omega^{xy}/\sqrt{3}$ be the single-qutrit Fourier transform ($F^4 = I$). Its eigenvalues are $+1, -1, +i$, with normalized eigenvectors
\[
 |H_3^+\rangle = |H_3\rangle = \frac{(1+\sqrt{3})|0\rangle + |1\rangle + |2\rangle}{\sqrt{6 + 2\sqrt{3}}}, \qquad
 |H_3^-\rangle = \frac{(1-\sqrt{3})|0\rangle + |1\rangle + |2\rangle}{\sqrt{6 - 2\sqrt{3}}}, \qquad
 |S\rangle = \frac{|1\rangle - |2\rangle}{\sqrt{2}}.
\]
Because $\sqrt{3} \notin \mathbb{Q}(\omega)$, the Galois automorphism $\tau \in \operatorname{Gal}(\mathbb{Q}(\omega, \sqrt{3})/\mathbb{Q}(\omega))$ sending $\sqrt{3} \mapsto -\sqrt{3}$ fixes every $n$-qutrit stabilizer state (which lives over $\mathbb{Z}[\omega]$) and maps $|H_3^+\rangle^{\otimes n}$ to the orthogonal state $|H_3^-\rangle^{\otimes n}$. Hence any stabilizer span $W$ containing $|H_3^+\rangle^{\otimes n}$ also contains $|H_3^-\rangle^{\otimes n}$, so the rank-two orthogonal projector
\[
 A = |H_3^+\rangle\langle H_3^+|^{\otimes n} + |H_3^-\rangle\langle H_3^-|^{\otimes n}
\]
satisfies $A \le P_W$, $\operatorname{Tr}(A) = 2$, and $\operatorname{Tr}(A^2) = 2$.

Define the Hermitian operator $H_{\mathrm{op}} = (F + F^\dagger)/2$, which has eigenvalues $+1$ on $|H_3^+\rangle$, $-1$ on $|H_3^-\rangle$, and $0$ on $|S\rangle$. Partition the eight non-identity single-qutrit Weyl labels $\mathbb{F}_3^2 \setminus \{0\}$ into the two orbits of $F$:
\[
 \mathcal{A} = \{(0,1), (0,2), (1,0), (2,0)\}, \qquad \mathcal{B} = \{(1,1), (1,2), (2,1), (2,2)\}.
\]
Symbolic computation verifies the exact Weyl expansions
\[
 H_{\mathrm{op}} = \frac{1}{2\sqrt{3}}\left(\sum_{u \in \mathcal{A}} D_u - \sum_{v \in \mathcal{B}} D_v\right), \qquad
 H_{\mathrm{op}}^2 = \frac{2}{3} I + \frac{1}{6}\sum_{u \in \mathbb{F}_3^2 \setminus \{0\}} D_u.
\]
In particular, $\operatorname{Tr}(H_{\mathrm{op}}) = 0$. Moreover, every $u \in \mathcal{A}$ and $v \in \mathcal{B}$ anticommute ($[u, v] \neq 0 \bmod 3$), while two vectors within $\mathcal{A}$ (or within $\mathcal{B}$) commute if and only if they are proportional.

## 2. Exact $\mathbb{Z}[\omega]$ overlap test and three-copy shared-check exclusion

For three copies, write the unnormalized state as $h_+^{\otimes 3} = \psi_0 + \sqrt{3}\,\psi_1$ with $\psi_0, \psi_1 \in \mathbb{Z}^{27}$. Since $\{1, \sqrt{3}\}$ is linearly independent over $\mathbb{Q}(\omega)$, a three-qutrit stabilizer state $|\sigma\rangle \in \mathbb{Z}[\omega]^{27}$ satisfies
\[
 \langle \sigma | D_u | H_3^{\otimes 3} \rangle = 0 \iff \langle \sigma | D_u | \psi_0 \rangle = 0 \ \text{and}\ \langle \sigma | D_u | \psi_1 \rangle = 0.
\]
Fix $n \ge 4$, assume $\chi(|H_3\rangle^{\otimes (n-3)}) \ge r$, put $K = r + 1 < 3^n$, and suppose for contradiction that $K$ linearly independent unit-norm stabilizer states $v_1, \dots, v_K$ span $W \ni |H_3\rangle^{\otimes n}$ (after dropping dependencies and padding with computational-basis rays).

Exhaustive exact $\mathbb{Z}[\omega]$ evaluation over all $30{,}240$ three-qutrit stabilizer rays ($29{,}840$ bright on $|H_3\rangle^{\otimes 3}$) shows that **all $364$ of the $364$** non-identity projective lines $w \in \mathbb{P}(\mathbb{F}_3^6)$ admit a bright three-qutrit stabilizer bra $\langle b|$ satisfying $\langle b | D_w | H_3^{\otimes 3} \rangle = \langle b | D_w^2 | H_3^{\otimes 3} \rangle = 0$.

If two distinct columns $v_i, v_j$ share any non-identity signed Weyl check $\omega^{-c} D_u$ ($u \neq 0$), pick any three sites $\{s_1, s_2, s_3\}$ containing at least one support site of $u$. Then $w = u|_{s_1 s_2 s_3} \neq 0$, and applying $(\langle b|_{s_1 s_2 s_3} \otimes I_{\text{rest}})\Pi_{c'}(D_u)$ ($c' \neq c$) kills both $v_i$ and $v_j$ while yielding $\frac{1}{3}\langle b | H_3^{\otimes 3} \rangle |H_3\rangle^{\otimes (n-3)} \neq 0$, contradicting $\chi(|H_3\rangle^{\otimes (n-3)}) \ge r$. Hence $L_i \cap L_j = \{0\}$ for every non-orthogonal pair, giving
\[
 |\langle v_i | v_j \rangle|^2 \le \mu^2 := 3^{-n} \qquad (i \neq j).
\]

## 3. Three-copy local exclusion of all $(\mathcal{A} \times \mathcal{A}) \cup (\mathcal{B} \times \mathcal{B})$ weight-2 checks

Suppose some column $v_1$ carries a weight-two stabilizer check $D_Q v_1 = \omega^{a_1} v_1$ supported on two sites $\{s_1, s_2\}$ with $Q \in (\mathcal{A} \times \mathcal{A}) \cup (\mathcal{B} \times \mathcal{B})$ ($16$ projective lines, $3$ phases each). Pick any third site $s_3 \notin \{s_1, s_2\}$ and any second column $v_2$ ($K \ge 2$). The restriction $V_2 = \pi_{s_1 s_2 s_3}(L_2) \subset \mathbb{F}_3^6$ is a coisotropic subspace of $\mathbb{F}_3^6$ ($\dim V_2 \in \{3, 4, 5, 6\}$).

Let $\mathcal{G}(Q, a_1) \subset Q^\perp \subset \mathbb{F}_3^6$ be the set of labels $r \in Q^\perp$ admitting a bright three-qutrit stabilizer bra $\langle b|$ with $D_Q |b\rangle = \omega^a |b\rangle$ ($a \neq a_1$) and $\langle b | D_r | H_3^{\otimes 3} \rangle = \langle b | D_r^2 | H_3^{\otimes 3} \rangle = 0$. If $V_2$ meets $\mathcal{G}(Q, a_1)$, a global stabilizer $D_P$ of $v_2$ restricting to $r \in V_2 \cap \mathcal{G}(Q, a_1)$ commutes with $D_Q$, so $(\langle b|_{s_1 s_2 s_3} \otimes I)\Pi_{c'}(D_P)$ eliminates both $v_1$ and $v_2$ and leaves $|H_3\rangle^{\otimes (n-3)}$ in at most $K - 2 = r - 1$ terms, contradiction.

The certificate enumerates all $5{,}125$ coisotropic subspaces of $\mathbb{F}_3^6$ ($1$ of dimension $6$, $364$ of dimension $5$, $3{,}640$ of dimension $4$, and $1{,}120$ Lagrangians of dimension $3$) and verifies in exact $\mathbb{Z}[\omega]$ arithmetic that for **every** one of the $16 \times 3 = 48$ pairs $(Q, a_1)$, **every** coisotropic subspace of $\mathbb{F}_3^6$ intersects $\mathcal{G}(Q, a_1)$ (zero surviving subspaces, zero slots). Hence no column carries any weight-two check in $(\mathcal{A} \times \mathcal{A}) \cup (\mathcal{B} \times \mathcal{B})$.

## 4. Disjoint-matching second-moment bound and centered Gram contradiction

Set $M = \sum_{j=1}^n H_{\mathrm{op}, j}$. In the product eigenbasis $\{|H_3^+\rangle, |H_3^-\rangle, |S\rangle\}^{\otimes n}$, $M^2$ is positive semidefinite with eigenvalue $n^2$ on both Galois endpoints ($A$), so $A \preceq M^2 / n^2$.

Fix any column $v_i$. Form the graph $G$ on $\{1, \dots, n\}$ whose edges $\{j, k\}$ are pairs supporting at least one weight-two stabilizer of $v_i$ (necessarily in $(\mathcal{A} \times \mathcal{B}) \cup (\mathcal{B} \times \mathcal{A})$). We claim $G$ has maximum degree at most $1$ (a disjoint matching). Indeed, if $\{j, k\}$ and $\{j, l\}$ ($k \neq l$) carried weight-two stabilizers $D_{u_j} D_{v_k}$ and $D_{u_j'} D_{v_l'}$ of $v_i$, commutation on site $j$ requires $[u_j, u_j'] = 0$. By symplectic separation of $\mathcal{A}$ and $\mathcal{B}$, $u_j$ and $u_j'$ must be proportional (same orbit), so $v_k$ and $v_l'$ lie in the opposite orbit; eliminating site $j$ yields a weight-two stabilizer of $v_i$ on $\{k, l\}$ in $\mathcal{A} \times \mathcal{A}$ or $\mathcal{B} \times \mathcal{B}$, contradicting Section 3.

Now expand $M^2 = \sum_{j=1}^n H_{\mathrm{op}, j}^2 + 2 \sum_{j < k} H_{\mathrm{op}, j} H_{\mathrm{op}, k}$:
- For any non-edge $\{j, k\} \notin E(G)$, $v_i$ has no weight-two stabilizer on $\{j, k\}$ and at most one of $\{j, k\}$ carries a weight-one stabilizer (else their product would put $\{j, k\}$ in $E(G)$). Because $\operatorname{Tr}(H_{\mathrm{op}}) = 0$, $\langle v_i | H_{\mathrm{op}, j} H_{\mathrm{op}, k} | v_i \rangle = 0$.
- For each matched edge $\{j, k\} \in E(G)$, the reduced state $\rho_{jk}$ is a two-qutrit stabilizer density matrix whose local stabilizer group avoids $(\mathcal{A} \times \mathcal{A}) \cup (\mathcal{B} \times \mathcal{B})$. Exhaustive rational evaluation over all $181$ allowed local stabilizer states proves $\operatorname{Tr}(\rho_{jk}(H_{\mathrm{op}, j} + H_{\mathrm{op}, k})^2) \le \frac{11}{6} < 2$.
- For each unmatched site $j$, $\langle v_i | H_{\mathrm{op}, j}^2 | v_i \rangle \le 1$ (since $H_{\mathrm{op}}^2 \preceq I$).

Summing over the disjoint matching and unmatched vertices gives $\langle v_i | M^2 | v_i \rangle \le n$, hence $\operatorname{Tr}(A |v_i\rangle\langle v_i|) \le 1/n$ and $\operatorname{Tr}(AB) \le U := K/n$ for $B = \sum_{i=1}^K |v_i\rangle\langle v_i|$. Centering $A$ ($\operatorname{Tr}(A) = \operatorname{Tr}(A^2) = 2$) and $B$ on the $K$-dimensional span $W$ gives
\[
 (2 - \operatorname{Tr}(AB))^2 \le \left(2 - \frac{4}{K}\right) K(K - 1) 3^{-n}.
\]
Whenever $U < 2$ and $(2 - U)^2 > (2 - 4/K) K(K - 1) 3^{-n}$, rank $K$ is excluded and $\chi(|H_3\rangle^{\otimes n}) \ge K + 1 = r + 2$.

## 5. Verified bounds ($m = 6 \dots 10$)

Replaying `verify_challenge/cert_h3_m4_to_m6_rank5_exact.py` establishes $\chi(|H_3\rangle^{\otimes 3}) \ge 4$ and $\chi(|H_3\rangle^{\otimes 4}) \ge 5$, and projection ($\langle 0 | H_3 \rangle > 0$) lifts $\chi(|H_3\rangle^{\otimes 5}) \ge 5$. The exact rational induction then certifies:

| $n$ | base $r$ at $n-3$ | excluded $K$ | $U = K/n$ | $\mu^2$ | $(2 - U)^2 - \text{err}^2$ | Certified bound |
|---:|---:|---:|---:|---:|---:|---|
| 6 | 4 | 5 | $5/6$ | $1/729$ | $1291/972$ | $\chi(H_3^6) \ge 6$ |
| 7 | 5 | 6 | $6/7$ | $1/2187$ | $138008/107163$ | $\chi(H_3^7) \ge 7$ |
| 8 | 5 | 6 | $3/4$ | $1/6561$ | $163385/104976$ | $\chi(H_3^8) \ge 7$ |
| 9 | 6 | 7 | $7/9$ | $1/19683$ | $9781/6561$ | $\chi(H_3^9) \ge 8$ |
| 10 | 7 | 8 | $4/5$ | $1/59049$ | $707888/492075$ | $\chi(H_3^{10}) \ge 9$ |

# Three-copy Bell contractions and matching second moments for the Norrell qutrit orbit

We prove that the exact stabilizer rank of the qutrit Norrell state $|N\rangle = (|0\rangle + |1\rangle - 2|2\rangle)/\sqrt{6}$ satisfies
\[
 \chi(|N\rangle^{\otimes 7}) \ge 7, \qquad \chi(|N\rangle^{\otimes 8}) \ge 7, \qquad \chi(|N\rangle^{\otimes 9}) \ge 8, \qquad \chi(|N\rangle^{\otimes 10}) \ge 9.
\]
Run `python verify_challenge/cert_n_bell_moments.py` to replay the exact bases $\chi(|N\rangle^{\otimes 3}) \ge 4$ and $\chi(|N\rangle^{\otimes 4}) \ge 5$ (`verify_challenge/cert_s_n_rank5_exact.py`) and verify every three-qutrit contraction, coisotropic obstruction over $\mathbb{F}_3^6$, covariance bound, and rational Gram inequality in exact $\mathbb{Z}[\omega_3]$ arithmetic (zero floating-point operations).

## 1. Single-qutrit geometry and orbit partition

Let $\omega = e^{2\pi i/3}$ and $D_{a,b} = \omega^{2ab} X^a Z^b$ ($a, b \in \mathbb{F}_3$). Partition the eight non-identity single-qutrit Weyl labels into the $X$-line and the six remaining operators:
\[
 \mathcal{X} = \{(1, 0), (2, 0)\}, \qquad \mathcal{O} = \{(0,1), (0,2), (1,1), (1,2), (2,1), (2,2)\}.
\]
Let $P_N = |N\rangle\langle N|$. Direct symbolic calculation verifies:
- For $D_{1,0} = X$, the $+1$ eigenstate $|+\rangle$ is dark ($\langle + | N \rangle = 0$), while both the $\omega$ and $\omega^2$ eigenstates are bright with $|\langle e | N \rangle|^2 = 1/2$.
- For each of the three lines $Z, XZ, XZ^2$ in $\mathcal{O}$, the three eigenstates have overlaps $\{1/6, 1/6, 2/3\}$ with $|N\rangle$.
- Every $u \in \mathcal{X}$ and $v \in \mathcal{O}$ anticommute ($[u, v] \neq 0 \bmod 3$), and two elements of $\mathcal{O}$ commute if and only if they are proportional.
- Computational postselection $\langle 0 | N \rangle = 1/\sqrt{6} \neq 0$ gives projection monotonicity $\chi(|N\rangle^{\otimes m}) \ge \chi(|N\rangle^{\otimes (m-1)})$.

## 2. Three-copy shared-check exclusion ($\mu^2 \le 3^{1-n}$)

Fix $n \ge 4$, assume $\chi(|N\rangle^{\otimes (n-3)}) \ge r$ ($r \ge 2$), put $K = r + 1 \ge 3$ ($K < 3^n$), and suppose for contradiction that $K$ linearly independent unit-norm stabilizer states $v_1, \dots, v_K$ span $W \ni |N\rangle^{\otimes n}$ (after dropping dependencies and padding with computational-basis rays).

Exhaustive exact $\mathbb{Z}[\omega]$ evaluation over all $30{,}240$ three-qutrit stabilizer rays ($28{,}691$ bright on $|N\rangle^{\otimes 3}$) proves that $357$ of the $364$ non-identity projective lines $w \in \mathbb{P}(\mathbb{F}_3^6)$ admit a bright three-qutrit stabilizer bra $\langle b|$ with $\langle b | D_w | N^{\otimes 3} \rangle = \langle b | D_w^2 | N^{\otimes 3} \rangle = 0$. The **only** $7$ non-eliminable projective lines in $\mathbb{P}(\mathbb{F}_3^6)$ are the $3$ weight-one $X$ lines $(X, I, I), (I, X, I), (I, I, X)$ and the $4$ full-weight pure-$X$ lines in $\mathcal{X}^{\otimes 3}$. In particular, **no** weight-two line and **no** line containing any letter from $\mathcal{O}$ survives.

Suppose two distinct columns $v_i, v_j$ share a non-identity signed Weyl check $\omega^{-c} D_u$ ($u \neq 0$):
- **Weight $1$**: If $u$ is supported on a single site $s$ ($D_u = D_{u_s, s}$), then $D_{u_s}$ has at least two bright eigenstates on $|N\rangle$ (two for $\mathcal{X}$, three for $\mathcal{O}$). Projecting site $s$ onto a bright eigenbra with eigenvalue $\neq \omega^c$ kills both $v_i$ and $v_j$ and leaves $\chi(|N\rangle^{\otimes (n-1)}) \le K - 2 = r - 1 < r \le \chi(|N\rangle^{\otimes (n-3)}) \le \chi(|N\rangle^{\otimes (n-1)})$, contradiction.
- **Weight $\ge 2$**: If $u$ has any site in $\mathcal{O}$ or any zero coordinate (so picking two support sites and that zero site gives a weight-two triple), then some three-site restriction $w = u|_{s_1 s_2 s_3}$ lies among the $357$ eliminable lines; applying $(\langle b|_{s_1 s_2 s_3} \otimes I)\Pi_{c'}(D_u)$ ($c' \neq c$) kills both $v_i$ and $v_j$ and yields $\chi(|N\rangle^{\otimes (n-3)}) \le K - 2 = r - 1$, contradiction.

Therefore every nonzero element of a shared signed subgroup $L_i \cap L_j$ must be pure-$X$ of **full weight $n$**. Any subspace of $\mathbb{F}_3^n$ of dimension $\ge 2$ contains a nonzero vector with a zero coordinate (eliminate coordinate $1$), so $\dim(L_i \cap L_j) \le 1$ and $|L_i \cap L_j| \le 3$, giving
\[
 |\langle v_i | v_j \rangle|^2 \le \mu^2 := 3^{1-n} \qquad (i \neq j).
\]

## 3. Three-copy local exclusion of all $(\mathcal{X} \times \mathcal{X}) \cup (\mathcal{O} \times \mathcal{O})$ weight-2 checks

We show that since $K \ge 3$, no column $v_1$ carries any weight-two stabilizer check $D_Q v_1 = \omega^{a_1} v_1$ supported on two sites $\{s_1, s_2\}$ with $Q \in (\mathcal{X} \times \mathcal{X}) \cup (\mathcal{O} \times \mathcal{O})$.

Fix $(Q, a_1)$, choose a third site $s_3 \notin \{s_1, s_2\}$, and consider any other column $v_2$ with coisotropic restriction $V_2 = \pi_{s_1 s_2 s_3}(L_2) \subset \mathbb{F}_3^6$. As in the $T_3$ and $H_3$ arguments, if $V_2$ meets $\mathcal{G}(Q, a_1)$ (labels $r \in Q^\perp$ admitting a bright bra in $Q \neq \omega^{a_1}$ orthogonal to $D_r |N^{\otimes 3}\rangle$ and $D_r^2 |N^{\otimes 3}\rangle$), both $v_1$ and $v_2$ are eliminated. Otherwise $V_2 \cap Q^\perp \subseteq \mathcal{B}(Q, a_1) := Q^\perp \setminus \mathcal{G}(Q, a_1)$.

- **Case $\mathcal{X} \times \mathcal{X}$** ($Q \in \{X_{s_1} X_{s_2},\, X_{s_1} X_{s_2}^2\}$, all $3$ phases): Exact $\mathbb{Z}[\omega]$ evaluation confirms $\mathcal{B}(Q, a_1) = \{X_{s_1}, X_{s_2}\}^\perp$, so $\operatorname{span}\{X_{s_1}, X_{s_2}\} \subseteq V_2^\perp + \langle Q \rangle$, forcing at least one of $\{X_{s_1}, X_{s_2}, Q^*\}$ into $V_2^\perp$ (where $Q^* = X_{s_1} X_{s_2}^2$ for $Q = X_{s_1} X_{s_2}$ and vice versa). Direct bright-bra killing eliminates all $9$ phase assignments for $a_1 \in \{1, 2\}$, and for $a_1 = 0$ leaves only the single signed weight-two slot $(Q^*, +1)$. Because weight-two shared checks are excluded (Section 2), at most one other column can occupy $(Q^*, +1)$, contradicting $K - 1 \ge 2$.
- **Case $\mathcal{O} \times \mathcal{O}$** ($18$ projective lines $\times$ $3$ phases): Enumerating all $5{,}125$ coisotropic subspaces of $\mathbb{F}_3^6$, the certificate verifies that every subspace avoiding $\mathcal{G}(Q, a_1)$ carries a local stabilizer line in $V_2^\perp$ whose every non-shared phase is directly killed by a bright bra in $Q \neq \omega^{a_1}$ (zero surviving slots for all $K \ge 2$).

## 4. Disjoint-matching covariance bound and quadratic second moment

Fix any column $v_i$. Because $v_i$ has no weight-two stabilizers in $(\mathcal{X} \times \mathcal{X}) \cup (\mathcal{O} \times \mathcal{O})$:
1. $v_i$ has at most one site $j_{\mathcal{X}}$ with a weight-one check in $\mathcal{X}$ ($p_a := \langle v_i | P_{N, j_{\mathcal{X}}} | v_i \rangle \in \{0, 1/2\}$) and at most one site $j_{\mathcal{O}}$ with a weight-one check in $\mathcal{O}$ ($p_b := \langle v_i | P_{N, j_{\mathcal{O}}} | v_i \rangle \in \{1/6, 2/3\}$); all remaining sites have $\langle v_i | P_{N, j} | v_i \rangle = 1/3$.
2. Every weight-two stabilizer of $v_i$ lies in $(\mathcal{X} \times \mathcal{O}) \cup (\mathcal{O} \times \mathcal{X})$. By symplectic separation of $\mathcal{X}$ and $\mathcal{O}$ (and pairwise non-commutation of distinct lines inside $\mathcal{O}$), the graph $G$ of pairs supporting weight-two stabilizers has maximum degree at most $1$ (a disjoint matching).
3. Any weight-one site $j_{\mathcal{X}}$ can only pair in $G$ with $j_{\mathcal{O}}$ (multiplying a weight-two check on $\{j_{\mathcal{X}}, k\}$ by $X_{j_{\mathcal{X}}}^{\mp 1}$ produces a weight-one $\mathcal{O}$-check on $k$), on which $\rho_{j_{\mathcal{X}}, j_{\mathcal{O}}} = \rho_{j_{\mathcal{X}}} \otimes \rho_{j_{\mathcal{O}}}$ has covariance $0$. Every other edge $\{j, k\} \in E(G)$ has no weight-one checks on $j$ or $k$. Since no two-qutrit Lagrangian avoids weight-one, $\mathcal{X} \times \mathcal{X}$, and $\mathcal{O} \times \mathcal{O}$ (verified exhaustively), $\rho_{jk}$ is generated by a single weight-two check $Q \in (\mathcal{X} \times \mathcal{O}) \cup (\mathcal{O} \times \mathcal{X})$, for which exact symbolic computation over all $12 \times 3 = 36$ cases proves
\[
 \operatorname{Cov}_{v_i}(P_{N, j}, P_{N, k}) = \operatorname{Tr}(\rho_{jk}(P_N \otimes P_N)) - \tfrac{1}{9} \le \tfrac{1}{36}.
\]

Let $M = \sum_{j=1}^n P_{N, j}$ (spectrum $\{0, 1, \dots, n\}$, unique eigenspace $M = n$ spanned by $|N\rangle^{\otimes n}$). Writing $p_a \in \{0, 1/3, 1/2\}$ and $p_b \in \{1/6, 1/3, 2/3\}$ (taking $1/3$ when absent) and $r_{\mathrm{free}} = n - \mathbf{1}_{p_a \neq 1/3} - \mathbf{1}_{p_b \neq 1/3}$, there are at most $\lfloor r_{\mathrm{free}}/2 \rfloor$ entangled matching edges, so $\mu_1 = p_a + p_b + \frac{n-2}{3}$ and
\[
 \operatorname{Var}_{v_i}(M) \le p_a(1 - p_a) + p_b(1 - p_b) + \frac{2(n - 2)}{9} + 2\left\lfloor\frac{r_{\mathrm{free}}}{2}\right\rfloor \frac{1}{36}.
\]
Using $|N\rangle\langle N|^{\otimes n} \preceq (M - a I)(M - b I)/((n - a)(n - b))$ for consecutive integers $0 \le a \le b \le n - 1$ ($b - a \le 1$) and the centered rank-one Gram inequality $(1 - K u(n))^2 \le (K - 1)^2 \mu^2$ gives an exact contradiction whenever $U = K u(n) < 1$ and $(1 - U)^2 > (K - 1)^2 3^{1-n}$.

## 5. Verified bounds ($m = 6 \dots 10$)

Replaying `verify_challenge/cert_s_n_rank5_exact.py` certifies $\chi(|N\rangle^{\otimes 3}) \ge 4$ and $\chi(|N\rangle^{\otimes 4}) \ge 5$, and projection lifts $\chi(|N\rangle^{\otimes 5}) \ge 5$. The exact rational induction then certifies:

| $n$ | base $r$ at $n-3$ | excluded $K$ | $(a, b)$ | $u(n)$ | $U = K u(n)$ | $\mu^2$ | $(1 - U)^2 - (K-1)^2\mu^2$ | Certified bound |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 6 | 4 | 5 | $(2, 2)$ | $31/288$ | $155/288$ | $3/729$ | $36683/248832$ | $\chi(N^6) \ge 6$ |
| 7 | 5 | 6 | $(2, 3)$ | $7/90$ | $7/15$ | $3/2187$ | $4559/18225$ | $\chi(N^7) \ge 7$ |
| 8 | 5 | 6 | $(2, 3)$ | $13/180$ | $13/30$ | $3/6561$ | $67727/218700$ | $\chi(N^8) \ge 7$ |
| 9 | 6 | 7 | $(3, 3)$ | $11/162$ | $77/162$ | $3/19683$ | $7081/26244$ | $\chi(N^9) \ge 8$ |
| 10 | 7 | 8 | $(3, 4)$ | $1/18$ | $4/9$ | $3/59049$ | $6026/19683$ | $\chi(N^{10}) \ge 9$ |

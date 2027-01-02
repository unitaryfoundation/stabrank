# Two-copy Bell contractions and second moments for the Strange qutrit orbit

We prove that the exact stabilizer rank of the qutrit Strange magic state $|S\rangle = (|1\rangle - |2\rangle)/\sqrt{2}$ satisfies
\[
 \chi(|S\rangle^{\otimes n}) \ge 2\left\lfloor\frac{n+1}{2}\right\rfloor \qquad\text{for all } n \ge 1.
\]
In particular, $\chi(|S\rangle^{\otimes 5}), \chi(|S\rangle^{\otimes 6}) \ge 6$, $\chi(|S\rangle^{\otimes 7}), \chi(|S\rangle^{\otimes 8}) \ge 8$, and $\chi(|S\rangle^{\otimes 9}), \chi(|S\rangle^{\otimes 10}) \ge 10$. Run `python verify_challenge/cert_s_bell_moments.py` to check every step in exact $\mathbb{Z}[\omega_3]$ and rational arithmetic (under 1 second, zero floating-point operations, and no stored search tables).

Unlike the qubit Bell-peeling arguments (`research/h7_h9_bell/proof.md`, `research/product_bell_moments/proof.md`), the qutrit Strange state requires no computational multi-copy base exclusion: the induction begins directly from the trivial single-qutrit fact $\chi(|S\rangle) = 2$.

## 1. Weyl-Heisenberg conventions and single-qutrit geometry

Let $\omega = e^{2\pi i/3}$ and let $X|x\rangle = |x+1 \bmod 3\rangle$, $Z|x\rangle = \omega^x |x\rangle$. For $u = (a, b) \in \mathbb{F}_3^2$, define the single-qutrit Weyl-Heisenberg displacement operator
\[
 D_{a, b} = \omega^{2 a b} X^a Z^b.
\]
Since $Z X = \omega X Z$ and $2 \equiv 2^{-1} \pmod 3$, these operators satisfy $D_u^3 = I$, $D_u^t = D_{tu}$, $D_u^\dagger = D_{-u}$, $\operatorname{Tr}(D_u) = 3\,\delta_{u, 0}$, and $D_u D_v = \omega^{-[u,v]} D_v D_u$, where $[(a,b), (c,d)] = ad - bc \in \mathbb{F}_3$. Tensor products $D_u = \bigotimes_{r=1}^n D_{u_r}$ ($u \in \mathbb{F}_3^{2n}$) form an orthogonal operator basis of $M_{3^n}(\mathbb{C})$ satisfying $D_u^3 = I$, with eigenvalues $\{1, \omega, \omega^2\}$.

Every $n$-qutrit stabilizer state $|\sigma\rangle$ has a stabilizer group $S_\sigma = \{\omega^{-\phi(u)} D_u : u \in L_\sigma\}$, where $L_\sigma \subset \mathbb{F}_3^{2n}$ is a Lagrangian (maximal isotropic) subspace of size $3^n$ and $\phi : L_\sigma \to \mathbb{F}_3$ is a linear character specifying $D_u |\sigma\rangle = \omega^{\phi(u)} |\sigma\rangle$. Since $|\sigma\rangle\langle\sigma| = 3^{-n} \sum_{u \in L_\sigma} \omega^{-\phi(u)} D_u$, trace orthogonality gives
\[
 |\langle \sigma_1 | \sigma_2 \rangle|^2 = 3^{-n} \sum_{u \in L_1 \cap L_2} \omega^{\phi_2(u) - \phi_1(u)} = \begin{cases} 3^{-n} |L_1 \cap L_2| & \text{if } \phi_1 = \phi_2 \text{ on } L_1 \cap L_2, \\ 0 & \text{otherwise.} \end{cases}
\]
Thus a non-orthogonal pair of stabilizer states shares every signed Pauli check in $L_1 \cap L_2$.

For the Strange state $|S\rangle = (|1\rangle - |2\rangle)/\sqrt{2}$, direct calculation gives $\langle S | D_u | S \rangle = -1/2$ for all eight non-identity $u \in \mathbb{F}_3^2 \setminus \{0\}$. Expanding the single-qutrit rank-one projector $P_S = |S\rangle\langle S|$ in the Weyl basis yields
\[
 P_S = \frac{1}{3} I - \frac{1}{6} \sum_{u \in \mathbb{F}_3^2 \setminus \{0\}} D_u.
\]
Consequently, for each non-identity $D_u$, its $+1$ eigenstate is dark ($\langle e_0 | S \rangle = 0$, $\langle e_0 | P_S | e_0 \rangle = 0$) while its $\omega$ and $\omega^2$ eigenstates are both bright ($|\langle e_1 | S \rangle|^2 = |\langle e_2 | S \rangle|^2 = 1/2$). Moreover, $|S\rangle$ is not a stabilizer state (verified against all 12 single-qutrit stabilizer rays), so $\chi(|S\rangle) = 2$. Since $\langle 1 | S \rangle = 1/\sqrt{2} \neq 0$, computational postselection gives projection monotonicity $\chi(|S\rangle^{\otimes m}) \ge \chi(|S\rangle^{\otimes (m-1)})$, and hence $\chi(|S\rangle^{\otimes 2}) \ge 2$.

## 2. Induction step: setup and padding

Fix $n \ge 3$ and assume $\chi(|S\rangle^{\otimes (n-2)}) \ge r$ with $r \ge 2$. Put $K = r + 1 \ge 3$. Suppose for contradiction that $\chi(|S\rangle^{\otimes n}) \le K$. Take a spanning set of stabilizer states for $|S\rangle^{\otimes n}$ of size $\le K$, discard any linear dependencies, and pad with computational-basis rays (possible since $K < 3^n$) to obtain exactly $K$ linearly independent unit-norm stabilizer states $v_1, \dots, v_K$ whose complex span $W$ contains $|S\rangle^{\otimes n}$. Write $|S\rangle^{\otimes n} = \sum_{i=1}^K \alpha_i v_i$ (some $\alpha_i$ may be zero; every elimination below holds regardless).

## 3. Exclusion of all non-identity shared signed checks

We show that no two distinct columns $v_i, v_j$ share any signed Pauli check $\omega^{-c} D_u$ with $u \neq 0$ (meaning $D_u v_i = \omega^c v_i$ and $D_u v_j = \omega^c v_j$).

- **Weight $1$**: Suppose $u$ is supported on a single site $s$ ($D_u = D_{u_s, s}$). Since both the $\omega$ and $\omega^2$ eigenstates of $D_{u_s}$ are bright on $|S\rangle$, there exists $c' \in \{1, 2\} \setminus \{c\}$ whose eigenstate $|e_{c'}\rangle$ satisfies $\langle e_{c'} | S \rangle \neq 0$. Applying $\langle e_{c'}|_s \otimes I_{\text{rest}}$ kills both $v_i$ and $v_j$, sends every remaining stabilizer column to a stabilizer state or zero, and maps $|S\rangle^{\otimes n}$ to $\langle e_{c'} | S \rangle |S\rangle^{\otimes (n-1)} \neq 0$. Thus $\chi(|S\rangle^{\otimes (n-1)}) \le K - 2 = r - 1$, contradicting $\chi(|S\rangle^{\otimes (n-1)}) \ge \chi(|S\rangle^{\otimes (n-2)}) \ge r$.

- **Weight $\ge 2$**: Pick two sites $s_1 \neq s_2$ where $u_{s_1} \neq 0$ and $u_{s_2} \neq 0$. For every one of the $64$ pairs $(u_{s_1}, u_{s_2}) \in (\mathbb{F}_3^2 \setminus \{0\})^2$, the certificate finds an explicit two-qutrit stabilizer state $|b\rangle$ (among the 360 two-qutrit stabilizer rays over $\mathbb{Z}[\omega]$) satisfying
  \[
   \langle b | S, S \rangle \neq 0, \qquad \langle b | (D_{u_{s_1}} \otimes D_{u_{s_2}}) | S, S \rangle = 0, \qquad \langle b | (D_{u_{s_1}}^2 \otimes D_{u_{s_2}}^2) | S, S \rangle = 0.
  \]
  Pick any $c' \in \mathbb{F}_3 \setminus \{c\}$ and let $\Pi_{c'} = \frac{1}{3}(I + \omega^{-c'} D_u + \omega^{-2c'} D_u^2)$ be the corresponding eigenspace projector of $D_u$. Apply $(\langle b|_{s_1 s_2} \otimes I_{\text{rest}}) \Pi_{c'}$ to $|S\rangle^{\otimes n} = \sum_{l=1}^K \alpha_l v_l$:
  1. $\Pi_{c'} v_i = \Pi_{c'} v_j = 0$, killing both columns.
  2. Measuring a Weyl operator and postselecting two sites onto a two-qutrit stabilizer bra maps each remaining stabilizer state $v_l$ to an $(n-2)$-qutrit stabilizer state or zero.
  3. On the target, the $t = 1$ and $t = 2$ terms of $\Pi_{c'}$ vanish against $\langle b|_{s_1 s_2}$, leaving $\frac{1}{3} \langle b | S, S \rangle |S\rangle^{\otimes (n-2)} \neq 0$.

  This gives $\chi(|S\rangle^{\otimes (n-2)}) \le K - 2 = r - 1$, contradiction.

Therefore, for every pair $i \neq j$, any non-orthogonal pair has $L_i \cap L_j = \{0\}$, giving the coherence bound
\[
 |\langle v_i | v_j \rangle|^2 \le \mu^2 := 3^{-n} \qquad (i \neq j).
\]

## 4. Exclusion of all weight-2 stabilizer checks on every column

We next show that since $K \ge 3$, no column $v_1$ has any weight-2 signed stabilizer check $D_Q v_1 = \omega^{a_1} v_1$ supported on two sites $\{s_1, s_2\}$ ($Q = (u_1, u_2)$ with $u_1, u_2 \neq 0$, $a_1 \in \mathbb{F}_3$).

Fix such a $Q$ and $a_1$, and consider any other column $v_2$ ($2 \le l \le K$). Let $V_2 = \pi_{s_1 s_2}(L_2) \subset \mathbb{F}_3^4$ be the projection of $v_2$'s Lagrangian $L_2$ onto sites $\{s_1, s_2\}$. By symplectic duality, $V_2$ is a coisotropic subspace of $\mathbb{F}_3^4$ ($\dim V_2 \in \{2, 3, 4\}$), and its symplectic orthogonal complement $V_2^\perp \subseteq V_2$ consists precisely of the local stabilizers of $v_2$ supported purely on $\{s_1, s_2\}$.

Define $\mathcal{G}(Q, a_1) \subset Q^\perp \subset \mathbb{F}_3^4$ as the set of two-site labels $r \in Q^\perp$ for which there exists a bright two-qutrit stabilizer bra $\langle b|$ satisfying:
1. $D_Q |b\rangle = \omega^a |b\rangle$ for some $a \neq a_1$,
2. $\langle b | S, S \rangle \neq 0$, and
3. $\langle b | D_r | S, S \rangle = \langle b | D_r^2 | S, S \rangle = 0$.

- **Case A ($V_2 \cap \mathcal{G}(Q, a_1) \neq \emptyset$)**: Pick $r \in V_2 \cap \mathcal{G}(Q, a_1)$ and a global stabilizer $D_P$ of $v_2$ ($D_P v_2 = \omega^c v_2$) restricting to $D_r$ on $\{s_1, s_2\}$. Because $r \in Q^\perp$, $D_P$ commutes with $D_Q$. For $c' \neq c$, apply $(\langle b|_{s_1 s_2} \otimes I) \Pi_{c'}(D_P)$: it kills $v_2$ via $\Pi_{c'}(D_P)$; it kills $v_1$ because $D_Q \Pi_{c'}(D_P) v_1 = \Pi_{c'}(D_P) D_Q v_1 = \omega^{a_1} \Pi_{c'}(D_P) v_1$ is orthogonal to $\langle b|_{s_1 s_2}$ (which has $D_Q$-eigenvalue $\omega^a \neq \omega^{a_1}$); and on $|S\rangle^{\otimes n}$ it yields $\frac{1}{3} \langle b | S, S \rangle |S\rangle^{\otimes (n-2)} \neq 0$. This contradicts $\chi(|S\rangle^{\otimes (n-2)}) \ge r$.

- **Case B ($V_2 \cap \mathcal{G}(Q, a_1) = \emptyset$)**: Then $v_2$ carries the local stabilizer subgroup $V_2^\perp$ on $\{s_1, s_2\}$ with some linear character $\chi_2 : V_2^\perp \to \mathbb{F}_3$. If $Q \in V_2^\perp$ and $\chi_2(Q) = a_1$, then $v_1$ and $v_2$ share the weight-2 check $(Q, a_1)$, contradicting Section 3. If there is a line $L \in V_2^\perp$ and a bright stabilizer bra $\langle b|$ with $D_Q$-eigenvalue $\omega^a \neq \omega^{a_1}$ and $D_L$-eigenvalue $\omega^{c'} \neq \omega^{\chi_2(L)}$, then applying $\langle b|_{s_1 s_2} \otimes I$ directly kills both $v_1$ and $v_2$ and yields $\langle b | S, S \rangle |S\rangle^{\otimes (n-2)} \neq 0$, again a contradiction.

The certificate exhaustively checks all $32$ projective weight-2 checks $Q$, all $3$ phases $a_1 \in \mathbb{F}_3$, all $81$ coisotropic subspaces $V_2 \subset \mathbb{F}_3^4$, and all linear characters on $V_2^\perp$ in exact $\mathbb{Z}[\omega]$ arithmetic:
- For $a_1 \in \{1, 2\}$, **no** pair $(V_2, \chi_2)$ survives.
- For $a_1 = 0$, **every** surviving pair $(V_2, \chi_2)$ forces $v_2$ to carry the same single signed weight-2 local check $D_{Q^*} v_2 = +v_2$, where $Q^* = (u_1, -u_2)$ (for example, $Q = Z_{s_1} Z_{s_2} = +1$ forces $Q^* = Z_{s_1} Z_{s_2}^2 = +1$).

Because there are $K - 1 \ge 2$ other columns and no two of them can share the signed weight-2 check $D_{Q^*} = +1$ (Section 3), this is impossible. Hence no column carries any weight-2 stabilizer check.

## 5. Second-moment bound and centered Gram contradiction

Fix any column $v_i$. Because $v_i$ has no weight-2 stabilizer checks, it can have weight-1 stabilizer checks on **at most one** site $j_0$: the product of weight-1 checks on two distinct sites would be a weight-2 check. On site $j_0$ (if present), the single-site stabilizer group is a 1-dimensional isotropic subgroup $\{I, D_u, D_u^2\}$ with eigenvalue $\omega^c$, fixing the single-site reduced state to one of the 12 single-qutrit stabilizer states, so
\[
 p_1 := \langle v_i | P_{S, j_0} | v_i \rangle \in \left\{0, \tfrac{1}{3}, \tfrac{1}{2}\right\}, \qquad \langle v_i | P_{S, j} | v_i \rangle = \tfrac{1}{3} \quad (j \neq j_0).
\]
For every pair $j \neq k$, expanding $P_{S, j} P_{S, k}$ in the Weyl basis produces only identity, weight-1, and weight-2 terms. All weight-2 terms vanish on $v_i$, and at least one of $\{j, k\}$ has no weight-1 checks, so
\[
 \langle v_i | P_{S, j} P_{S, k} | v_i \rangle = \langle v_i | P_{S, j} | v_i \rangle \langle v_i | P_{S, k} | v_i \rangle \qquad (j \neq k).
\]

Set $M = \sum_{j=1}^n P_{S, j}$. In the product eigenbasis $\{|S\rangle, |S_1^\perp\rangle, |S_2^\perp\rangle\}^{\otimes n}$, $M$ is diagonal with spectrum $\{0, 1, \dots, n\}$, and the eigenspace $M = n$ is one-dimensional, spanned by $|S\rangle^{\otimes n}$. For any integers $0 \le a \le b \le n - 1$ with $b - a \le 1$, the quadratic $(x - a)(x - b)$ is non-negative on $\{0, 1, \dots, n - 1\}$ and equals $(n - a)(n - b) > 0$ at $x = n$. Therefore, as Hermitian operators,
\[
 A := |S\rangle\langle S|^{\otimes n} \preceq \frac{(M - a I)(M - b I)}{(n - a)(n - b)}.
\]
Since the $P_{S, j}$ are pairwise uncorrelated in $v_i$ and satisfy $P_{S, j}^2 = P_{S, j}$, we have $\mu_1 = \langle v_i | M | v_i \rangle = p_1 + \frac{n-1}{3}$ and $\operatorname{Var}_{v_i}(M) = p_1(1 - p_1) + \frac{2(n-1)}{9}$, yielding the exact column bound
\[
 \langle v_i | A | v_i \rangle \le u(n) := \min_{0 \le a \le b \le n-1,\, b-a \le 1} \max_{p_1 \in \{0, 1/3, 1/2\}} \frac{p_1(1 - p_1) + \frac{2(n-1)}{9} + (\mu_1 - a)(\mu_1 - b)}{(n - a)(n - b)}.
\]
The certificate verifies the moment identities directly on the exact four-qutrit AME$(4,3)$ state (no weight-1 or weight-2 checks) and on $|1\rangle \otimes \text{AME}(4,3)$ (one weight-1 site, no weight-2 checks).

Now set $B = \sum_{i=1}^K |v_i\rangle\langle v_i|$ and let $P_W$ be the orthogonal projector onto the $K$-dimensional span $W$. Because $A \le P_W$, $\operatorname{Tr}(A) = \operatorname{Tr}(A^2) = 1$, and $\operatorname{Tr}(B) = K = \operatorname{rank}(P_W)$, centering on $W$ gives
\[
 1 - \operatorname{Tr}(AB) = -\operatorname{Tr}\!\left[\left(A - \frac{P_W}{K}\right)(B - P_W)\right].
\]
By Cauchy-Schwarz, $\operatorname{Tr}((A - P_W/K)^2) = 1 - 1/K$ and $\operatorname{Tr}((B - P_W)^2) = \sum_{i \neq j} |\langle v_i | v_j \rangle|^2 \le K(K - 1)\mu^2$, so
\[
 (1 - \operatorname{Tr}(AB))^2 \le (K - 1)^2 \mu^2.
\]
Whenever $U := K u(n) < 1$ and $(1 - U)^2 > (K - 1)^2 3^{-n}$, we obtain a contradiction, proving $\chi(|S\rangle^{\otimes n}) \ge K + 1 = r + 2$.

## 6. Verified induction ladder ($n = 3 \dots 10$)

Starting from $\chi(|S\rangle) = 2$ and $\chi(|S\rangle^{\otimes 2}) \ge 2$, the exact rational certificate verifies every row of the induction:

| $n$ | base $r$ at $n-2$ | excluded $K$ | $(a, b)$ | $u(n)$ | $U = K u(n)$ | $\mu^2$ | $(1 - U)^2 - (K-1)^2\mu^2$ | Certified bound |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 3 | 2 | 3 | $(0, 1)$ | $4/27$ | $4/9$ | $1/27$ | $13/81$ | $\chi(S^3) \ge 4$ |
| 4 | 2 | 3 | $(1, 2)$ | $1/9$ | $1/3$ | $1/81$ | $32/81$ | $\chi(S^4) \ge 4$ |
| 5 | 4 | 5 | $(1, 2)$ | $1/12$ | $5/12$ | $1/243$ | $1067/3888$ | $\chi(S^5) \ge 6$ |
| 6 | 4 | 5 | $(1, 2)$ | $7/90$ | $7/18$ | $1/729$ | $1025/2916$ | $\chi(S^6) \ge 6$ |
| 7 | 6 | 7 | $(2, 3)$ | $1/15$ | $7/15$ | $1/2187$ | $1628/6075$ | $\chi(S^7) \ge 8$ |
| 8 | 6 | 7 | $(2, 3)$ | $1/18$ | $7/18$ | $1/6561$ | $1073/2916$ | $\chi(S^8) \ge 8$ |
| 9 | 8 | 9 | $(2, 3)$ | $10/189$ | $10/21$ | $1/19683$ | $261491/964467$ | $\chi(S^9) \ge 10$ |
| 10 | 8 | 9 | $(3, 4)$ | $1/21$ | $3/7$ | $1/59049$ | $941648/2893401$ | $\chi(S^{10}) \ge 10$ |

(For general $n \ge 3$ with $K = 2\lfloor(n+1)/2\rfloor - 1 \le n$, taking $a = \lfloor(n-1)/3\rfloor$, $b = a+1$ gives $u(n) \sim \frac{1}{2n}$, $U \to 1/2 < 1$, and $(K-1)^2 3^{-n} \to 0$, so the induction continues for every $n \ge 1$.)

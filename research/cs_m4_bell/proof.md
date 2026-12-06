# Four-copy controlled-S lower bound by one-copy Bell peeling and filtered Gram dominance

We prove **$\chi(|CS\rangle^{\otimes 4}) \ge 7$**, raising the four-copy lower bound on the controlled-S orbit from 5 to 7 (against the verified upper bound $\chi(|CS\rangle^{\otimes 4}) \le 9$). Along the way the same argument gives a short, self-contained proof of $\chi(|CS\rangle^{\otimes 3}) \ge 5$ directly from the two-copy base $\chi(|CS\rangle^{\otimes 2}) \ge 3$.

Running `python verify_challenge/cert_cs_m4_bell_moments.py` replays the exact two-copy base (`cert_cs_m3_m4_exact.py`) and checks every finite claim below in exact arithmetic over $\mathbb{Z}[i]$, $\mathbb{Q}$, and $\mathbb{F}_2$, with no floating-point margins and no stored search tables.

This adapts the shared-check peeling and filtered-Gram method of `research/h7_h9_bell/proof.md` and `research/cat_bell_moments/proof.md` to the width-2 controlled-S orbit. Because each copy of $|CS\rangle$ already occupies two qubits, removing a single copy eliminates two columns at once, and the single-copy projector $P_{CS} = |CS\rangle\langle CS|$ itself supplies the annihilating filter.

## 1. Target state and exact Pauli expansion

The controlled-S magic state on two qubits is
$$
|CS\rangle = \frac{1}{2}\big(|00\rangle + |01\rangle + |10\rangle + i|11\rangle\big).
$$
Let $P(u)$ for $u \in \mathbb{F}_2^4$ denote the 16 Hermitian two-qubit Pauli operators ($P(u)^\dagger = P(u)$, $P(u)^2 = I_4$), with multiplication rule $P(u)P(v) = c(u, v) P(u + v)$, $c(u, v) \in \{1, -1, i, -i\}$, and symplectic form $[u, v] \in \mathbb{F}_2$ satisfying $c(u, v) = (-1)^{[u, v]} c(v, u)$.

Direct evaluation in $\mathbb{Z}[i]$ (`check_target_and_expansion`, cross-checked symbolically against `stabrank_verify.target_vector("CS", 1)`) shows that $\langle CS | P(u) | CS \rangle$ vanishes on $\{IZ, ZI, ZZ\}$ and equals $\pm \frac{1}{2}$ on the remaining 12 non-identity two-qubit Paulis:
$$
\mathcal{S}_+ = \big\{+IX, +IY, +ZX, -ZY, +XI, +XZ, +XX, +XY, +YI, -YZ, +YX, +YY\big\}.
$$
So the single-copy projector has the exact Pauli expansion
$$
P_{CS} = |CS\rangle\langle CS| = \frac{1}{4}\left(I_4 + \frac{1}{2}\sum_{(u, s) \in \mathcal{S}_+} s\,P(u)\right).
$$

There are 60 two-qubit stabilizer states (`enumerate_2qubit_stabs`, enumerated from the exact reduced-row-echelon parametrization and verified pairwise distinct up to phase over $\mathbb{Q}(i)$). Exactly 6 of them are orthogonal ("dark") to $|CS\rangle$.

## 2. General setup for one-copy peeling

Fix $m \ge 3$ ($n = 2m$ qubits) and assume $\chi(|CS\rangle^{\otimes (m-1)}) \ge r$. Let $K$ satisfy $2 \le K \le 2^{2m}$ and $K - 2 < r$. Suppose for contradiction that $\chi(|CS\rangle^{\otimes m}) \le K$.

Take a minimal spanning set of normalized $2m$-qubit stabilizer states for $|CS\rangle^{\otimes m}$ (size at most $K$, linearly independent) and pad it using computational-basis rays to exactly $K$ linearly independent normalized stabilizer states $s_1, \dots, s_K$. Let $S = [s_1 \cdots s_K] \in \mathbb{C}^{2^{2m} \times K}$. Then $S c = |CS\rangle^{\otimes m}$ for some $c \in \mathbb{C}^K \setminus \{0\}$. Every elimination below applies equally to original and padding columns, because any linear map sending $|CS\rangle^{\otimes m}$ to a nonzero multiple of $|CS\rangle^{\otimes (m-1)}$ while killing two columns leaves at most $K - 2 < r$ stabilizer columns spanning $|CS\rangle^{\otimes (m-1)}$.

## 3. Shared-check elimination and overlaps

**Lemma 1 (No shared non-identity signed check).** *No two distinct columns $s_a, s_b$ ($a \ne b$) share any non-identity signed $2m$-qubit Pauli check $P = \pm (P_1 \otimes \dots \otimes P_m) \ne \pm I$.*

*Proof.* Since $P$ is non-identity, there is a copy $j \in \{1, \dots, m\}$ with $P_j \ne II$. For every one of the 15 non-identity Hermitian two-qubit Paulis $P(u)$, `check_shared_checks` exhibits a dark two-qubit stabilizer state $b_0$ ($\langle b_0 | CS \rangle = 0$) whose translate $b = P(u) b_0$ is bright ($\langle b | CS \rangle \ne 0$) and satisfies $\langle b | P(u) | CS \rangle = \langle b_0 | CS \rangle = 0$. Taking $P(u) = P_j$, the linear map
$$
T = (\langle b|_j \otimes I_{\neq j})\,\frac{I - P}{2}
$$
sends every stabilizer state to an unnormalized $(2m-2)$-qubit stabilizer state or zero (signed Pauli postselection followed by Clifford decoding of $\langle b|$ and computational-basis postselection), kills both $s_a$ and $s_b$, and sends the target to
$$
T|CS\rangle^{\otimes m} = \frac{1}{2}\Big(\langle b | CS \rangle |CS\rangle^{\otimes (m-1)} \mp \langle b | P_j | CS \rangle\, P_{\neq j}|CS\rangle^{\otimes (m-1)}\Big) = \frac{\langle b | CS \rangle}{2}|CS\rangle^{\otimes (m-1)} \ne 0.
$$
Thus $|CS\rangle^{\otimes (m-1)}$ would lie in the span of at most $K - 2 < r$ stabilizer states, contradicting $\chi(|CS\rangle^{\otimes (m-1)}) \ge r$. $\square$

Let $L_i \subset \mathbb{F}_2^{4m}$ be the unsigned stabilizer Lagrangian of $s_i$ ($|L_i| = 2^{2m}$) with sign map $\sigma_i : L_i \to \{+1, -1\}$, so $|s_i\rangle\langle s_i| = 2^{-2m} \sum_{u \in L_i} \sigma_i(u) P(u)$. For $i \ne k$, trace orthogonality gives
$$
|\langle s_i | s_k \rangle|^2 = 2^{-2m} \sum_{u \in L_i \cap L_k} \sigma_i(u)\sigma_k(u).
$$
The relative sign $\chi_{ik}(u) = \sigma_i(u)\sigma_k(u)$ is a homomorphism $L_i \cap L_k \to \{+1, -1\}$ whose kernel is the group of shared signed checks, which is $\{0\}$ by Lemma 1. Writing $\mu = 2^{-m}$, two cases arise for every pair $i \ne k$:

1. **Non-orthogonal ($\langle s_i | s_k \rangle = g \ne 0$):** $\chi_{ik}$ is trivial, so $L_i \cap L_k = \{0\}$, $|g| = \mu$, and $\mathbb{F}_2^{4m} = L_i \oplus L_k$.
2. **Orthogonal ($\langle s_i | s_k \rangle = 0$):** $\chi_{ik}$ is nontrivial with trivial kernel, so $L_i \cap L_k = \{0, h\}$ for a unique $h \ne 0$ with $\sigma_i(h) = -\sigma_k(h)$. For any Hermitian $2m$-qubit Pauli $P(q)$, translating $s_k$ flips its sign on $h$ by $(-1)^{[q, h]}$, giving
   $$
   |\langle s_i | P(q) | s_k \rangle| = \begin{cases} \sqrt{2}\,\mu, & [q, h] = 1, \\ 0, & [q, h] = 0. \end{cases}
   $$

## 4. Local one-copy obstructions and exclusion of positive checks

Fix a copy $j \in \{1, \dots, m\}$. A signed two-qubit Pauli $(u, \epsilon) \in (\mathbb{F}_2^4 \setminus \{0\}) \times \{+1, -1\}$ is *obstructed* if there exists a dark two-qubit stabilizer state $b_0$ (with unsigned stabilizer group $L_{b_0}$) and a companion check $u' \in L_{b_0} \setminus \{0, u\}$ such that $\epsilon P(u) b_0 = -b_0$ and every translate $b_1 = P(r_j) b_0$ with $[r_j, u] = 0$, $[r_j, u'] = 1$ is bright on $|CS\rangle$.

In `check_local_obstructions`, exact $\mathbb{Z}[i]$ verification shows that 18 signed two-qubit Paulis are obstructed, including all 12 positive-weight checks in $\mathcal{S}_+$ (together with $\pm IZ, \pm ZI, \pm ZZ$).

**Lemma 2 (Four-slot forcing).** *If column $A = s_a$ carries an obstructed one-copy check $(\epsilon P(u))_j \otimes I_{\neq j}$ with companion $u'$, then every other column $B = s_b$ ($b \ne a$) must carry one of the four signed one-copy checks $\{(u', +1), (u', -1), (u + u', +1), (u + u', -1)\}$ supported purely on copy $j$.*

*Proof.* Embed $u, u'$ into $\mathbb{F}_2^{4m}$ on copy $j$. If neither $u'$ nor $u + u'$ lies in $L_B$, then $u' \notin L_B + \langle u \rangle = (L_B \cap u^\perp)^\perp$ (since $L_B^\perp = L_B$), so there exists $r \in L_B$ with $[r, u] = 0$ and $[r, u'] = 1$. (`check_local_obstructions` also checks this symplectic alternative exhaustively on all 67 linear subspaces of $\mathbb{F}_2^4$.) Let $R = \sigma_B(r) P(r) = \eta (P(r_j)_j \otimes P(r_{\neq j})_{\neq j})$ be the signed check fixing $B$. Because $u, u'$ vanish outside copy $j$, $[r_j, u] = 0$ and $[r_j, u'] = 1$, so $b_1 = P(r_j) b_0$ is bright on $|CS\rangle$, satisfies $\langle b_1 | P(r_j) | CS \rangle = \langle b_0 | CS \rangle = 0$, and stays in the $-1$ eigenspace of $\epsilon P(u)$ since $P(r_j)$ commutes with $P(u)$. Applying
$$
T = (\langle b_1|_j \otimes I_{\neq j})\,\frac{I - R}{2}
$$
kills $B$ (since $R B = B$), kills $A$ (since $R$ commutes with $Q := (\epsilon P(u))_j \otimes I_{\neq j}$, keeping $(I-R)A$ in the $+1$ eigenspace of $Q$ while $\langle b_1|_j$ lies in the $-1$ eigenspace), and sends $|CS\rangle^{\otimes m}$ to $\frac{1}{2}\langle b_1 | CS \rangle |CS\rangle^{\otimes (m-1)} \ne 0$, leaving at most $K - 2 < r$ stabilizers spanning $|CS\rangle^{\otimes (m-1)}$, a contradiction. $\square$

**Corollary (No positive-weight one-copy check at $K = 4$ or $K = 6$).**

- **At $K = 6$ ($m = 4, r = 5$):** There are $K - 1 = 5$ other columns and only 4 signed slots, all non-identity. By Lemma 1 no two columns can share a slot, so no obstructed check can occur at all.
- **At $K = 4$ ($m = 3, r = 3$):** For each column $s_i$, let $S_j(s_i)$ be its set of non-identity signed checks supported purely on copy $j$. Because $S_j(s_i) \cup \{+II\}$ is an abelian subgroup of the signed two-qubit Pauli group not containing $-II$, its unsigned labels form an isotropic subspace of $\mathbb{F}_2^4$ (1 of dimension 0, 15 of dimension 1, 15 of dimension 2), giving exactly $1 + 30 + 60 = 91$ possible check sets (the 60 size-3 sets coinciding with the stabilizer groups of the 60 two-qubit stabilizer states). By Lemmas 1 and 2, if $S_j(s_1)$ contains an obstructed check, then $S_j(s_1), \dots, S_j(s_4)$ are all non-empty, pairwise disjoint (hence distinct), and mutually satisfy every obstruction constraint. Exhaustive backtracking (`check_k4_closure`) finds **0** valid 4-tuples containing any of the 12 checks in $\mathcal{S}_+$. As a positive control, the same search at $K = 3$ recovers valid triples, including the exact one-copy check signature of the board's rank-3 witness `bounds/CS-m2-upper-3.json`.

## 5. Filtered Gram matrix and strict diagonal dominance

Define the Hermitian annihilator on $2m$ qubits:
$$
F = I - \frac{1}{m}\sum_{j=1}^m P_{CS}^{(j)} = \frac{3}{4} I - \frac{1}{8m} \sum_{j=1}^m \sum_{(u, s) \in \mathcal{S}_+} s\,P(u)^{(j)}.
$$
Since $P_{CS}^{(j)} |CS\rangle^{\otimes m} = |CS\rangle^{\otimes m}$ for every $j$, we have $F |CS\rangle^{\otimes m} = 0$, hence $(S^\dagger F S) c = 0$ with $c \ne 0$.

### Diagonal entries

At $K = 4$ or $K = 6$, no column $s_i$ is fixed by any positive-weight check $s P(u)^{(j)}$ with $(u, s) \in \mathcal{S}_+$. Because a Hermitian Pauli expectation on a stabilizer state belongs to $\{-1, 0, +1\}$, every term satisfies $\langle s_i | s P(u)^{(j)} | s_i \rangle \le 0$. Therefore,
$$
(S^\dagger F S)_{ii} = \frac{3}{4} - \frac{1}{8m}\sum_{j=1}^m \sum_{(u, s) \in \mathcal{S}_+} \langle s_i | s P(u)^{(j)} | s_i \rangle \ge \frac{3}{4}.
$$

### Off-diagonal entries ($i \ne k$)

**Orthogonal pairs ($\langle s_i | s_k \rangle = 0$).** By Section 3, $L_i \cap L_k = \{0, h\}$ with $h \ne 0$, the identity term of $F$ vanishes, and $|\langle s_i | P(u)^{(j)} | s_k \rangle|$ equals $\sqrt{2}\,\mu$ if $[u, h_j] = 1$ and $0$ otherwise. Checking all 16 values of $h_j \in \mathbb{F}_2^4$ (`check_off_diagonal_bounds`) shows at most 8 of the 12 probes in $\mathcal{S}_+$ anticommute with $h_j$. Averaging over $j = 1, \dots, m$ gives
$$
|(S^\dagger F S)_{ik}| \le \frac{1}{8m} \cdot 8m \cdot \sqrt{2}\,\mu = \sqrt{2}\,\mu.
$$

**Non-orthogonal pairs ($\langle s_i | s_k \rangle = g \ne 0$, $|g| = \mu$).** Because $\mathbb{F}_2^{4m} = L_i \oplus L_k$, every one-copy Pauli label $u \in \mathbb{F}_2^4$ on copy $j$ splits uniquely as $u = r(u) + t(u)$ with $r(u) \in L_i$, $t(u) \in L_k$ linear in $u$. Letting $R(u) = \sigma_i(r(u)) P(r(u))$ and $T(u) = \sigma_k(t(u)) P(t(u))$, we have $P(u)^{(j)} = w(u) R(u) T(u)$ where $w(u) = \langle s_i | P(u)^{(j)} | s_k \rangle / g \in \{1, -1, i, -i\}$. Since $R(u)R(v) = R(u+v)$ and $T(u)T(v) = T(u+v)$, comparing $P(u)P(v) = c(u, v) P(u+v)$ with $w(u)w(v) R(u)T(u)R(v)T(v)$ gives the exact cocycle identity
$$
w(u + v) = c(u, v)^{-1} (-1)^{B(u, v)} w(u) w(v), \qquad B(u, v) := [t(u), r(v)] \in \mathbb{F}_2.
$$
Because $L_i$ and $L_k$ are isotropic, $B$ is a bilinear form on $\mathbb{F}_2^4$ satisfying $B(u, v) + B(v, u) = [u, v]$ (so its $4 \times 4$ matrix $M$ over $\mathbb{F}_2$ satisfies $M + M^T = J$, leaving $2^{10} = 1024$ matrices). Setting $u = v$ with $c(u, u) = 1$ gives $w(u)^2 = (-1)^{B(u, u)}$; the cocycle law determines $w$ on all of $\mathbb{F}_2^4$ from the 4 basis values $w(e_a)$, leaving 2 choices for each, hence $1024 \times 16 = 16{,}384$ possible maps $w$ in total. Exhaustive exact evaluation over all $16{,}384$ maps (`check_off_diagonal_bounds`, also confirming the full 256-pair cocycle law on every map) establishes
$$
\left|\frac{\langle s_i | I - P_{CS}^{(j)} | s_k \rangle}{\langle s_i | s_k \rangle}\right|^2 = \left|\frac{3}{4} - \frac{1}{8}\sum_{(u, s) \in \mathcal{S}_+} s\,w(u)\right|^2 \le \frac{49}{16},
$$
i.e., $|\langle s_i | I - P_{CS}^{(j)} | s_k \rangle| \le \frac{7}{4}\mu$ on every copy $j$. Averaging over $j = 1, \dots, m$ gives $|(S^\dagger F S)_{ik}| \le \frac{7}{4}\mu$. (Note that at $m = 4, K = 6$, even the trivial triangle inequality $|\frac{3}{4} - \frac{1}{8}\sum s w(u)| \le \frac{9}{4}$ already suffices.)

### Contradiction by diagonal dominance

Since $\frac{49}{16} > 2$, every off-diagonal entry satisfies $|(S^\dagger F S)_{ik}| \le \frac{7}{4}\mu$. If $(K - 1)^2 \cdot \frac{49}{16}\mu^2 < \left(\frac{3}{4}\right)^2 = \frac{9}{16}$, then $S^\dagger F S$ is strictly diagonally dominant and hence nonsingular, contradicting $(S^\dagger F S)c = 0$ with $c \ne 0$.

| $m$ | Base input $r$ | Excluded $K$ | Obstruction | $\mu^2 = 4^{-m}$ | Diag$^2$ lower | Row-sum$^2$ upper | Exact margin | Concluded bound |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 3 | 3 (`cert_cs_m3_m4_exact.py`) | 4 | $K=4$ local closure | $1/64$ | $9/16$ | $441/1024$ | $135/1024 > 0$ | $\chi(|CS\rangle^{\otimes 3}) \ge 5$ |
| 4 | 5 (step 1 above) | 6 | pigeonhole ($5 > 4$) | $1/256$ | $9/16$ | $1225/4096$ | $1079/4096 > 0$ | $\chi(|CS\rangle^{\otimes 4}) \ge 7$ |

(At $m = 4, K = 6$, the trivial bound $9/4$ gives row-sum$^2$ upper $2025/4096$ and margin $279/4096 > 0$.)

## 6. Verification

Run `python verify_challenge/cert_cs_m4_bell_moments.py`. It replays `verify_challenge/cert_cs_m3_m4_exact.py` to confirm $\chi(|CS\rangle^{\otimes 2}) \ge 3$ afresh, performs all exact $\mathbb{Z}[i]$, $\mathbb{Q}$, and $\mathbb{F}_2$ checks above, and prints `CERTIFIED chi(CS^3) >= 5` and `CERTIFIED chi(CS^4) >= 7`.

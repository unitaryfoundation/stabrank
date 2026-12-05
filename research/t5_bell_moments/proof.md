# Two-copy Bell contractions and signed Wigner-PSD bounds for the ququint $T_5$ orbit

We prove that the exact stabilizer rank of the five-copy ququint magic state $|T_5\rangle^{\otimes 5}$, where $|T_5\rangle = \frac{1}{\sqrt{5}} \sum_{x \in \mathbb{F}_5} \omega_5^{x^3} |x\rangle$ ($\omega_5 = e^{2\pi i/5}$), satisfies
\[
 \chi(|T_5\rangle^{\otimes 5}) \ge 7.
\]
This strictly improves upon the prior attested lower bound of $6$ (`bounds/T5-m5-lower-6.json`, which rested on a 28.9 CPU-hour offline enumeration) and upgrades the cell to the `verified` tier. Run `python verify_challenge/cert_t5_bell_moments.py` to replay the exact base $\chi(|T_5\rangle^{\otimes 2}) \ge 5$ (`verify_challenge/cert_t5_m2_to_m5_exact.py`), verify all $120$ two-copy shared-check eliminators over all $3{,}900$ two-ququint stabilizer rays in exact $\mathbb{Z}[\omega_5]$ arithmetic, and check Sylvester's criterion for the $5 \times 5$ rational signed Wigner-PSD witness in exact $\mathbb{Q}(\omega_5)/\mathbb{Q}(\sqrt{5})$ arithmetic (~25 seconds, zero floating-point operations).

## 1. Weyl-Heisenberg conventions and discrete Wigner non-negativity

Let $\omega = e^{2\pi i/5}$, $X|x\rangle = |x+1 \bmod 5\rangle$, $Z|x\rangle = \omega^x |x\rangle$, and for $u = (a, b) \in \mathbb{F}_5^2$ put
\[
 D_{a, b} = \omega^{3 a b} X^a Z^b \qquad (3 \equiv 2^{-1} \bmod 5).
\]
Then $D_u^5 = I$, $D_u^t = D_{tu}$, $D_u^\dagger = D_{-u}$, and $D_u D_v D_u^\dagger = \omega^{-[u, v]} D_v$, where $[(a,b), (c,d)] = ad - bc \in \mathbb{F}_5$. Define the parity operator $A_0 = \frac{1}{5} \sum_{v \in \mathbb{F}_5^2} D_v$ ($A_0|x\rangle = |-x \bmod 5\rangle$) and the $25$ single-ququint phase-point operators $A_u = D_u A_0 D_u^\dagger = \frac{1}{5}\sum_{v \in \mathbb{F}_5^2} \omega^{-[u, v]} D_v$. On $n$ ququints, $A_{\mathbf{u}} = \bigotimes_{j=1}^n A_{u_j}$ ($\mathbf{u} \in \mathbb{F}_5^{2n}$) satisfies $\operatorname{Tr}(A_{\mathbf{u}} A_{\mathbf{v}}) = 5^n \delta_{\mathbf{u}, \mathbf{v}}$, so every operator $O$ expands as $O = 5^{-n} \sum_{\mathbf{u}} \operatorname{Tr}(A_{\mathbf{u}} O) A_{\mathbf{u}}$.

Every $n$-ququint stabilizer state $|\sigma\rangle$ has projector $|\sigma\rangle\langle\sigma| = 5^{-n} \sum_{v \in L_\sigma} \omega^{-\phi(v)} D_v$, where $L_\sigma \subset \mathbb{F}_5^{2n}$ is a Lagrangian subspace of size $5^n$ and $\phi : L_\sigma \to \mathbb{F}_5$ is linear. Its discrete Wigner function is
\[
 W_\sigma(\mathbf{u}) := 5^{-n} \langle \sigma | A_{\mathbf{u}} | \sigma \rangle = 5^{-2n} \sum_{v \in L_\sigma} \omega^{[\mathbf{u}, v] - \phi(v)} = \begin{cases} 5^{-n} & \text{if } [\mathbf{u}, v] = \phi(v)\ \forall v \in L_\sigma, \\ 0 & \text{otherwise.} \end{cases}
\]
Thus $W_\sigma(\mathbf{u}) \ge 0$ for all $\mathbf{u} \in \mathbb{F}_5^{2n}$ and $\sum_{\mathbf{u}} W_\sigma(\mathbf{u}) = \operatorname{Tr}(|\sigma\rangle\langle\sigma|) = 1$.

## 2. Exact $5 \times 5$ signed Wigner-PSD witness for $|T_5\rangle$

For any single-ququint Hermitian operator $\Lambda = \frac{1}{5} \sum_{u \in \mathbb{F}_5^2} \lambda_u A_u$ with real coefficients $\lambda_u = \operatorname{Tr}(A_u \Lambda)$ satisfying
1. $|\lambda_u| \le c$ for all $u \in \mathbb{F}_5^2$, and
2. $\Lambda \succeq |T_5\rangle\langle T_5|$ as $5 \times 5$ Hermitian operators,

tensor monotonicity of positive semidefinite order gives $\Lambda^{\otimes n} \succeq |T_5\rangle\langle T_5|^{\otimes n} \succeq 0$ for every $n \ge 1$. Consequently, for **every** $n$-ququint stabilizer state $|\sigma\rangle$,
\[
 |\langle \sigma | T_5^{\otimes n} \rangle|^2 \le \langle \sigma | \Lambda^{\otimes n} | \sigma \rangle = \sum_{\mathbf{u} \in \mathbb{F}_5^{2n}} W_\sigma(\mathbf{u}) \prod_{j=1}^n \lambda_{u_j} \le \sum_{\mathbf{u} \in \mathbb{F}_5^{2n}} W_\sigma(\mathbf{u})\, c^n = c^n.
\]
Note that this requires no local weight-two stabilizer exclusion: it holds unconditionally for every $n$-ququint stabilizer state.

Under the order-$5$ Clifford symmetry $C_5 = T_5 X T_5^\dagger$ fixing $|T_5\rangle$, the $25$ values of $\langle T_5 | A_u | T_5 \rangle$ split into five orbits of size $5$, taking the exact $\mathbb{Q}(\sqrt{5})$ values $-\frac{\sqrt{5}}{5}, 0, \frac{5-\sqrt{5}}{10}, \frac{\sqrt{5}}{5}, \frac{5+\sqrt{5}}{10}$. Assigning the rational coefficients
\[
 \lambda_u = \left(-\frac{11}{25},\; \frac{9}{50},\; \frac{14}{25},\; \frac{14}{25},\; \frac{14}{25}\right)
\]
on these five orbits respectively gives $|\lambda_u| \le c := \frac{14}{25}$ for all $25$ phase points. The certificate verifies in exact polynomial arithmetic over $\mathbb{Q}[z]/(z^4+z^3+z^2+z+1)$ that all five leading principal minors of $M = \Lambda - |T_5\rangle\langle T_5|$ are strictly positive real numbers in $\mathbb{Q}(\sqrt{5})$ (checked purely by rational squaring inequalities $A^2 > 5 B^2$). By Sylvester's criterion, $M \succ 0$, hence $\Lambda \succeq |T_5\rangle\langle T_5|$ and
\[
 |\langle \sigma | T_5^{\otimes 5} \rangle|^2 \le \left(\frac{14}{25}\right)^5 = \frac{537824}{9765625} \qquad \text{for every } 5\text{-ququint stabilizer state } |\sigma\rangle.
\]

## 3. Exact two-copy shared-check exclusion ($\mu^2 \le 1/125$)

Replaying `verify_challenge/cert_t5_m2_to_m5_exact.py` certifies $\chi(|T_5\rangle^{\otimes 2}) \ge 5$, and computational postselection ($\langle 0 | T_5 \rangle = 1/\sqrt{5} \neq 0$) gives $\chi(|T_5\rangle^{\otimes 3}) \ge 5$.

Suppose for contradiction that $\chi(|T_5\rangle^{\otimes 5}) \le 6$. Discarding dependencies and padding with computational-basis rays gives $K = 6$ linearly independent unit-norm stabilizer states $v_1, \dots, v_6$ spanning $W \ni |T_5\rangle^{\otimes 5}$.

Suppose two distinct columns $v_i, v_j$ share a signed five-ququint Weyl check $\omega^{-c} D_u$ ($u = ((a_1, b_1), \dots, (a_5, b_5)) \in \mathbb{F}_5^{10} \setminus \{0\}$). If on some pair of sites $\{s_1, s_2\}$ there exists a two-ququint stabilizer bra $\langle b|$ satisfying $\langle b | T_5^{\otimes 2} \rangle \neq 0$ and $\langle b | (D_{u_{s_1}}^t \otimes D_{u_{s_2}}^t) | T_5^{\otimes 2} \rangle = 0$ for all $t = 1, 2, 3, 4$, then applying $(\langle b|_{s_1 s_2} \otimes I_{\text{rest}})\Pi_{c'}(D_u)$ ($c' \neq c$) kills both $v_i$ and $v_j$, sends every other stabilizer column to a three-ququint stabilizer state or zero, and maps $|T_5\rangle^{\otimes 5}$ to $\frac{1}{5} \langle b | T_5^{\otimes 2} \rangle |T_5\rangle^{\otimes 3} \neq 0$. This yields $\chi(|T_5\rangle^{\otimes 3}) \le K - 2 = 4$, contradicting $\chi(|T_5\rangle^{\otimes 3}) \ge 5$.

Exact $\mathbb{Z}[\omega_5]$ evaluation over all $3{,}900$ two-ququint stabilizer rays ($3{,}530$ bright on $|T_5\rangle^{\otimes 2}$) certifies that two families of pairs $(u_{s_1}, u_{s_2}) \in (\mathbb{F}_5^2)^2$ are two-copy eliminable:
1. All $20$ pure-$Z$ pairs $((0, b_1), (0, b_2))$ with $b_1 \neq b_2$ (including $(I, Z^b)$ and $(Z^b, I)$ for $b \neq 0$).
2. All $100$ opposite-$X$-power pairs $((a_1, b_1), (a_2, b_2))$ with $a_1, a_2 \in \mathbb{F}_5^*$ and $a_1 + a_2 \equiv 0 \pmod 5$.

Let $H = L_i \cap L_j \subseteq \mathbb{F}_5^{10}$ be the shared unsigned subgroup of a non-orthogonal pair $(v_i, v_j)$, and let $\pi_X : H \to \mathbb{F}_5^5$ extract the $X$-exponents $(a_1, \dots, a_5)$.
- Every nonzero $u \in \ker \pi_X$ has $a_r = 0$ everywhere and must avoid family (1), forcing $b_1 = \dots = b_5$, so $\ker \pi_X \subseteq \langle Z^{\otimes 5} \rangle$ has size at most $5$.
- If $\operatorname{im} \pi_X \subseteq \mathbb{F}_5^5$ had dimension $\ge 2$, then on some pair of coordinates $(s_1, s_2)$ the projection $\operatorname{im} \pi_X \to \mathbb{F}_5^2$ would be surjective and therefore contain $(1, 4)$, contradicting family (2). Hence $|\operatorname{im} \pi_X| \le 5$.

By rank-nullity, $|L_i \cap L_j| = |\ker \pi_X| \cdot |\operatorname{im} \pi_X| \le 25$, giving the exact coherence bound
\[
 |\langle v_i | v_j \rangle|^2 \le \mu^2 := \frac{25}{5^5} = \frac{1}{125} \qquad (i \neq j).
\]

## 4. Centered Gram contradiction

Set $A = |T_5\rangle\langle T_5|^{\otimes 5}$ and $B = \sum_{i=1}^6 |v_i\rangle\langle v_i|$. Section 2 gives
\[
 \operatorname{Tr}(AB) \le U := 6 \cdot \left(\frac{14}{25}\right)^5 = \frac{3226944}{9765625} < 1.
\]
Centering $A$ ($\operatorname{Tr}(A) = \operatorname{Tr}(A^2) = 1$) and $B$ on the $6$-dimensional span $W \supseteq \operatorname{range}(A)$ gives $(1 - \operatorname{Tr}(AB))^2 \le (K - 1)^2 \mu^2 = 25/125 = 1/5$. Yet
\[
 (1 - U)^2 - \frac{1}{5} = \left(\frac{6538681}{9765625}\right)^2 - \frac{1}{5} = \frac{23680862891636}{95367431640625} > 0,
\]
a contradiction. Therefore $\chi(|T_5\rangle^{\otimes 5}) \ge 7$.

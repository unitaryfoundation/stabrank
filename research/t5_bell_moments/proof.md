# Two-copy Bell contractions and signed Wigner-PSD bounds for the ququint $T_5$ orbit

We prove that the exact stabilizer rank of the ququint magic state $|T_5\rangle = \frac{1}{\sqrt{5}} \sum_{x \in \mathbb{F}_5} \omega_5^{x^3} |x\rangle$ ($\omega_5 = e^{2\pi i/5}$) satisfies
\[
 \chi(|T_5\rangle^{\otimes 4}) \ge 6, \qquad \chi(|T_5\rangle^{\otimes 5}) \ge 7.
\]
This upgrades `T5-m4-lower-6` from the `attested` tier (which rested on a 28.9 CPU-hour offline census of 2.8 billion modular candidates) to the `verified` tier, and strictly improves `T5-m5` from `6` (`attested`) to `7` (`verified`). Run `python verify_challenge/cert_t5_bell_moments.py` to replay the exact base $\chi(|T_5\rangle^{\otimes 2}) \ge 5$ (`verify_challenge/cert_t5_m2_to_m5_exact.py`), verify all $120$ two-copy shared-check eliminators and all $156$ projective lines for direct one-column contraction over all $3{,}900$ two-ququint stabilizer rays in exact $\mathbb{Z}[\omega_5]$ arithmetic, check Sylvester's criterion for the $5 \times 5$ rational signed Wigner-PSD witness in exact $\mathbb{Q}(\omega_5)/\mathbb{Q}(\sqrt{5})$ arithmetic, and certify both rational Gram contradictions (~35 seconds, zero floating-point operations).

## 1. Weyl-Heisenberg conventions and discrete Wigner non-negativity

Let $\omega = e^{2\pi i/5}$, $X|x\rangle = |x+1 \bmod 5\rangle$, $Z|x\rangle = \omega^x |x\rangle$, and for $u = (a, b) \in \mathbb{F}_5^2$ put
\[
 D_{a, b} = \omega^{3 a b} X^a Z^b \qquad (3 \equiv 2^{-1} \bmod 5).
\]
Then $D_u^5 = I$, $D_u^t = D_{tu}$, $D_u^\dagger = D_{-u}$, and $D_u D_v D_u^\dagger = \omega^{-[u, v]} D_v$, where $[(a,b), (c,d)] = ad - bc \in \mathbb{F}_5$. Define the parity operator $A_0 = \frac{1}{5} \sum_{v \in \mathbb{F}_5^2} D_v$ ($A_0|x\rangle = |-x \bmod 5\rangle$) and the $25$ single-ququint phase-point operators $A_u = D_u A_0 D_u^\dagger = \frac{1}{5}\sum_{v \in \mathbb{F}_5^2} \omega^{-[u, v]} D_v$. Each $A_u$ satisfies $\operatorname{Tr}(A_u) = 1$ and $\operatorname{Tr}(A_u A_v) = 5\delta_{u,v}$. On $n$ ququints, $A_{\mathbf{u}} = \bigotimes_{j=1}^n A_{u_j}$ ($\mathbf{u} \in \mathbb{F}_5^{2n}$) satisfies $\operatorname{Tr}(A_{\mathbf{u}} A_{\mathbf{v}}) = 5^n \delta_{\mathbf{u}, \mathbf{v}}$, so every operator $O$ expands as $O = 5^{-n} \sum_{\mathbf{u}} \operatorname{Tr}(A_{\mathbf{u}} O) A_{\mathbf{u}}$.

Every $n$-ququint stabilizer state $|\sigma\rangle$ has projector $|\sigma\rangle\langle\sigma| = 5^{-n} \sum_{v \in L_\sigma} \omega^{-\phi(v)} D_v$, where $L_\sigma \subset \mathbb{F}_5^{2n}$ is a Lagrangian subspace of size $5^n$ and $\phi : L_\sigma \to \mathbb{F}_5$ is linear. Its discrete Wigner function is
\[
 W_\sigma(\mathbf{u}) := 5^{-n} \langle \sigma | A_{\mathbf{u}} | \sigma \rangle = 5^{-2n} \sum_{v \in L_\sigma} \omega^{[\mathbf{u}, v] - \phi(v)} = \begin{cases} 5^{-n} & \text{if } [\mathbf{u}, v] = \phi(v)\ \forall v \in L_\sigma, \\ 0 & \text{otherwise.} \end{cases}
\]
Thus $W_\sigma(\mathbf{u}) \ge 0$ for all $\mathbf{u} \in \mathbb{F}_5^{2n}$ and $\sum_{\mathbf{u}} W_\sigma(\mathbf{u}) = \operatorname{Tr}(|\sigma\rangle\langle\sigma|) = 1$.

## 2. Exact $5 \times 5$ signed Wigner-PSD witness for $|T_5\rangle$

For any single-ququint Hermitian operator $\Lambda = \frac{1}{5} \sum_{u \in \mathbb{F}_5^2} \lambda_u A_u$ with real coefficients $\lambda_u = \operatorname{Tr}(A_u \Lambda)$ satisfying $\Lambda \succeq |T_5\rangle\langle T_5|$, tensor monotonicity of positive semidefinite order gives $\Lambda^{\otimes n} \succeq |T_5\rangle\langle T_5|^{\otimes n} \succeq 0$ for every $n \ge 1$. Consequently, for every $n$-ququint stabilizer state $|\sigma\rangle$,
\[
 |\langle \sigma | T_5^{\otimes n} \rangle|^2 \le \langle \sigma | \Lambda^{\otimes n} | \sigma \rangle = \sum_{\mathbf{u} \in \mathbb{F}_5^{2n}} W_\sigma(\mathbf{u}) \prod_{j=1}^n \lambda_{u_j}.
\]
In particular, if $|\lambda_u| \le c$ for all $u \in \mathbb{F}_5^2$, then $|\langle \sigma | T_5^{\otimes n} \rangle|^2 \le c^n$ unconditionally for every $n$-ququint stabilizer state $|\sigma\rangle$.

Under the order-$5$ Clifford symmetry $C_5 = T_5 X T_5^\dagger$ fixing $|T_5\rangle$, the $25$ values of $\langle T_5 | A_u | T_5 \rangle$ split into five orbits $O_0, \dots, O_4$ of size $5$, taking the exact $\mathbb{Q}(\sqrt{5})$ values $-\frac{\sqrt{5}}{5}, 0, \frac{5-\sqrt{5}}{10}, \frac{\sqrt{5}}{5}, \frac{5+\sqrt{5}}{10}$. Assigning the rational coefficients
\[
 \lambda_u = \left(-\frac{11}{25},\; \frac{9}{50},\; \frac{14}{25},\; \frac{14}{25},\; \frac{14}{25}\right)
\]
on $O_0, \dots, O_4$ respectively gives $|\lambda_u| \le c := \frac{14}{25}$ for all $25$ phase points. The certificate verifies in exact polynomial arithmetic over $\mathbb{Q}[z]/(z^4+z^3+z^2+z+1)$ that all five leading principal minors of $M = \Lambda - |T_5\rangle\langle T_5|$ are strictly positive real numbers in $\mathbb{Q}(\sqrt{5})$ (checked purely by rational squaring inequalities $A^2 > 5 B^2$). By Sylvester's criterion, $M \succ 0$, hence $\Lambda \succeq |T_5\rangle\langle T_5|$ and
\[
 |\langle \sigma | T_5^{\otimes 5} \rangle|^2 \le \left(\frac{14}{25}\right)^5 = \frac{537824}{9765625} \qquad \text{for every } 5\text{-ququint stabilizer state } |\sigma\rangle.
\]

## 3. Exact two-copy shared-check exclusion ($\mu^2 \le 25 / 5^n$)

Replaying `verify_challenge/cert_t5_m2_to_m5_exact.py` certifies $\chi(|T_5\rangle^{\otimes 2}) \ge 5$, and computational postselection ($\langle 0 | T_5 \rangle = 1/\sqrt{5} \neq 0$) gives $\chi(|T_5\rangle^{\otimes 3}) \ge 5$.

Fix $(n, K) \in \{(4, 5), (5, 6)\}$ so that $K - 2 < 5 \le \chi(|T_5\rangle^{\otimes (n-2)})$. Suppose for contradiction that $\chi(|T_5\rangle^{\otimes n}) \le K$. Discarding dependencies and padding with computational-basis rays gives $K$ linearly independent unit-norm stabilizer states $v_1, \dots, v_K$ spanning $W \ni |T_5\rangle^{\otimes n}$.

Suppose two distinct columns $v_i, v_j$ share a signed $n$-ququint Weyl check $\omega^{-c} D_u$ ($u \in \mathbb{F}_5^{2n} \setminus \{0\}$). If on some pair of sites $\{s_1, s_2\}$ there exists a two-ququint stabilizer bra $\langle b|$ satisfying $\langle b | T_5^{\otimes 2} \rangle \neq 0$ and $\langle b | (D_{u_{s_1}}^t \otimes D_{u_{s_2}}^t) | T_5^{\otimes 2} \rangle = 0$ for all $t = 1, 2, 3, 4$, then applying $(\langle b|_{s_1 s_2} \otimes I_{\text{rest}})\Pi_{c'}(D_u)$ ($c' \neq c$) kills both $v_i$ and $v_j$, sends every other stabilizer column to an $(n-2)$-ququint stabilizer state or zero, and maps $|T_5\rangle^{\otimes n}$ to $\frac{1}{5} \langle b | T_5^{\otimes 2} \rangle |T_5\rangle^{\otimes (n-2)} \neq 0$. This yields $\chi(|T_5\rangle^{\otimes (n-2)}) \le K - 2 < 5$, contradiction.

Exact $\mathbb{Z}[\omega_5]$ evaluation over all $3{,}900$ two-ququint stabilizer rays ($3{,}530$ bright on $|T_5\rangle^{\otimes 2}$) certifies that two families of pairs $(u_{s_1}, u_{s_2}) \in (\mathbb{F}_5^2)^2$ are two-copy eliminable:
1. All $20$ pure-$Z$ pairs $((0, b_1), (0, b_2))$ with $b_1 \neq b_2$ (including $(I, Z^b)$ and $(Z^b, I)$ for $b \neq 0$).
2. All $100$ opposite-$X$-power pairs $((a_1, b_1), (a_2, b_2))$ with $a_1, a_2 \in \mathbb{F}_5^*$ and $a_1 + a_2 \equiv 0 \pmod 5$.

Let $H = L_i \cap L_j \subseteq \mathbb{F}_5^{2n}$ be the shared unsigned subgroup of a non-orthogonal pair $(v_i, v_j)$, and let $\pi_X : H \to \mathbb{F}_5^n$ extract the $X$-exponents $(a_1, \dots, a_n)$.
- Every nonzero $u \in \ker \pi_X$ has $a_r = 0$ everywhere and must avoid family (1), forcing $b_1 = \dots = b_n$, so $\ker \pi_X \subseteq \langle Z^{\otimes n} \rangle$ has size at most $5$.
- If $\operatorname{im} \pi_X \subseteq \mathbb{F}_5^n$ had dimension $\ge 2$, then on some pair of coordinates $(s_1, s_2)$ the projection $\operatorname{im} \pi_X \to \mathbb{F}_5^2$ would be surjective and therefore contain $(1, 4)$, contradicting family (2). Hence $|\operatorname{im} \pi_X| \le 5$.

By rank-nullity, $|L_i \cap L_j| = |\ker \pi_X| \cdot |\operatorname{im} \pi_X| \le 25$, giving the exact coherence bound
\[
 |\langle v_i | v_j \rangle|^2 \le \mu^2 := \frac{25}{5^n} \qquad (i \neq j).
\]

## 4. Direct one-column contraction and zero-weight-(1,2) Wigner-PSD dual bound at $m = 4$

At $n = 4$ and $K = 5$, we have $K - 1 = 4 < 5 \le \chi(|T_5\rangle^{\otimes 2})$. Suppose any single column $v_i$ carries any non-identity weight-1 or weight-2 stabilizer check $D_Q v_i = \omega^{a_1} v_i$ supported on some pair of sites $\{s_1, s_2\}$ ($Q \in \mathbb{F}_5^4 \setminus \{0\}$, $a_1 \in \mathbb{F}_5$). Exhaustive exact $\mathbb{Z}[\omega_5]$ verification over all $156$ projective lines in $\mathbb{P}(\mathbb{F}_5^4)$ (covering all $624$ non-identity $Q$) and all $3{,}530$ bright two-ququint stabilizer rays certifies that every $(Q, a_1)$ admits at least $75$ bright stabilizer eigenstates $|b\rangle$ with $D_Q |b\rangle = \omega^a |b\rangle$, $a \neq a_1$. Applying $\langle b|_{s_1 s_2} \otimes I_{\text{rest}}$ kills $v_i$, maps the remaining $4$ columns to two-ququint stabilizer states or zero, and preserves $|T_5\rangle^{\otimes 2}$ up to a nonzero scalar, contradicting $\chi(|T_5\rangle^{\otimes 2}) \ge 5$.

Hence **no column $v_i$ carries any weight-1 or weight-2 Weyl stabilizer**: $\langle v_i | D_u | v_i \rangle = 0$ for every weight-1 and weight-2 Weyl operator $D_u$.

Let $o : \mathbb{F}_5^2 \to \{0,1,2,3,4\}$ map each phase point to its size-$5$ Wigner orbit. Define the single-ququint Hermitian operator $B_1 = \frac{1}{5} \sum_u f_1(o(u)) A_u$ and two-ququint Hermitian operator $B_2 = \frac{1}{25} \sum_{u_1, u_2} F_2(o(u_1), o(u_2)) A_{u_1} \otimes A_{u_2}$ using the exact rational orbit values
\[
 f_1 = \left(\frac{19}{1000}, -\frac{17}{1000}, -\frac{1}{1500}, -\frac{1}{1500}, -\frac{1}{1500}\right), \qquad
 F_2 = \frac{1}{1000}\begin{pmatrix}
  87 & -6 & -27 & -27 & -27 \\
  -6 & 24 & -6 & -6 & -6 \\
  -27 & -6 & 11 & 11 & 11 \\
  -27 & -6 & 11 & 11 & 11 \\
  -27 & -6 & 11 & 11 & 11
 \end{pmatrix}.
\]
Because every orbit has size $5$, $\operatorname{Tr}(A_u) = 1$, $\sum_{a=0}^4 f_1(a) = 0$, and $\sum_{a=0}^4 F_2(a, b) = 0$ for all $b$:
- $\operatorname{Tr}(B_1) = 0$, so $B_1$ is purely weight $1$ in the Weyl basis;
- $\operatorname{Tr}_1(B_2) = \operatorname{Tr}_2(B_2) = 0$, so all weight-$0$ and weight-$1$ Weyl coefficients of $B_2$ vanish identically and $B_2$ is purely weight $2$.

Therefore $\langle v_i | B_{1, j} | v_i \rangle = 0$ and $\langle v_i | B_{2, jk} | v_i \rangle = 0$ for every column $v_i$ and all sites $j < k$. By discrete Wigner non-negativity ($W_{v_i}(\mathbf{u}) \ge 0$, $\sum_{\mathbf{u}} W_{v_i}(\mathbf{u}) = 1$),
\[
 |\langle v_i | T_5^{\otimes 4} \rangle|^2 \le \langle v_i | \Bigl(\Lambda^{\otimes 4} - \sum_{j=1}^4 B_{1,j} - \sum_{1 \le j < k \le 4} B_{2,jk}\Bigr) | v_i \rangle
 \le \max_{(o_1,o_2,o_3,o_4) \in \{0..4\}^4} \Bigl[\prod_{j=1}^4 \lambda_{o_j} - \sum_{j=1}^4 f_1(o_j) - \sum_{j<k} F_2(o_j, o_k)\Bigr] = \frac{27821}{781250}.
\]

## 5. Centered Gram contradictions

Set $A = |T_5\rangle\langle T_5|^{\otimes n}$ ($\operatorname{Tr}(A) = \operatorname{Tr}(A^2) = 1$) and $B = \sum_{i=1}^K |v_i\rangle\langle v_i|$. Centering $A$ and $B$ on the $K$-dimensional span $W \supseteq \operatorname{range}(A)$ gives $(1 - \operatorname{Tr}(AB))^2 \le (K - 1)^2 \mu^2$.

- **At $n = 4, K = 5$**: $\operatorname{Tr}(AB) \le U := 5 \cdot \frac{27821}{781250} = \frac{27821}{156250} < 1$ and $(K - 1)^2 \mu^2 = 16/25$, yet
  \[
   (1 - U)^2 - \frac{16}{25} = \left(\frac{128429}{156250}\right)^2 - \frac{16}{25} = \frac{869008041}{24414062500} > 0,
  \]
  contradiction. Therefore $\chi(|T_5\rangle^{\otimes 4}) \ge 6$.
- **At $n = 5, K = 6$**: $\operatorname{Tr}(AB) \le U := 6 \cdot \left(\frac{14}{25}\right)^5 = \frac{3226944}{9765625} < 1$ and $(K - 1)^2 \mu^2 = 25/125 = 1/5$, yet
  \[
   (1 - U)^2 - \frac{1}{5} = \left(\frac{6538681}{9765625}\right)^2 - \frac{1}{5} = \frac{23680862891636}{95367431640625} > 0,
  \]
  contradiction. Therefore $\chi(|T_5\rangle^{\otimes 5}) \ge 7$.

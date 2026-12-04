# Bell tests on tensor powers of the square-root phase and face-centre states

We use Jonas Helsen's [shared-check and Bell argument for the H orbit](../h7_h9_bell/proof.md). Two changes matter here. The face state has an order-three Clifford symmetry, so *all* offsite Pauli pairs can be tested. The square-root phase state does not have the local symmetry used for H. Instead it gives four Galois endpoints: two orthogonal **Bloch axes**, but four generally *nonorthogonal* many-body rays. Summing the second moments of the two axes cancels the mixed Pauli pairs. We keep the overlaps of the four rays in the Gram estimate.

Let $f$ be one of the board's `qubit_T` (Bravyi–Kitaev face-centre) or `qubit_sqrtT` states. Write $t_n=f^{\otimes n}$. Assume $\chi(t_{n-2})\ge r$, set $K=r+1$, and suppose $t_n$ is in a span $W$ of at most $K$ stabilizer rays. Discard dependent columns and extend with computational-basis rays to exactly $K$ independent normalized columns $s_i$; $K<2^n$. Everything below also applies to the added columns. The final strict inequality rules out this span, giving $\chi(t_n)\ge r+2$.

## Galois endpoints in the same span

Stabilizer rays scale to columns over $\mathbb Q(i)$, so $W$ is cut out by linear equations over that field. Applying an automorphism fixing $i$ to the equations evaluated on the *unnormalized* product target shows that each conjugate is in $W$; each can then be independently normalized.

* For the face state, the ratio of amplitudes is $(1+i)(\sqrt3-1)/2$. Changing the sign of $\sqrt3$ sends the Bloch direction $u=(1,1,1)/\sqrt3$ to $-u$. The two endpoints are the products of the states in these opposite directions.
* For the square-root phase state put $\zeta=e^{i\pi/8}$. The maps $\zeta\mapsto\zeta^{1+4a}$ for $a=0,1,2,3$ fix $i=\zeta^4$. The conjugate single-qubit states are $(1,i^a\zeta)/\sqrt2$. Their Bloch directions are $u,v,-u,-v$, where $u=(c,s,0)$, $v=(-s,c,0)$, $c=\cos(\pi/8)$ and $s=\sin(\pi/8)$. Opposite states are orthogonal; adjacent states have squared overlap $1/2$.

Let $A$ be the **sum** of the normalized endpoint-product projectors (not the projector onto their span). Let $h=1$ for the face orbit, $2$ for the square root. Then $d=\operatorname{Tr}A=2h$. For face, $\operatorname{Tr}A^2=2$; for square root, $\operatorname{Tr}A^2=4+8/2^n$ since there are eight ordered adjacent pairs. The script calculates these overlaps from the Bloch directions and checks the first direction against `orbit_state`.

## Removing two columns with a Pauli and a Bell bra

Opposite-outcome Pauli postselection and contraction with a stabilizer bra each send a stabilizer to a stabilizer or zero (throughout, unnormalized postselection is fine). A product of these maps which kills two columns and sends $t_n$ to a nonzero multiple of $t_{n-2}$ is impossible: it would leave at most $K-2<r$ columns spanning the latter.

First consider a common signed check $P$ of two columns. If two sites have unequal unsigned letters $a,b\in\{I,X,Y,Z\}$, put $b_0=(|01\rangle-|10\rangle)/\sqrt2$ and $b_1=(a\otimes b)b_0$. Apply $(I-P)/2$ followed by $\langle b_1|$ on those sites. Both columns vanish. On the term $Pt_n$ the contraction vanishes by antisymmetry; on $t_n$ its squared local overlap is $(1-|\langle f|ab|f\rangle|^2)/2>0$. Indeed $ab$ is proportional to a nonidentity Pauli, and neither orbit is a Pauli eigenstate. For the face orbit independent applications of $SH$ fix the target ray and cycle $X,Z,Y$ with no signs. Thus even a constant nonidentity word may be made unequal. For square root, do not twist: all we may conclude is that a common check has a constant word.

For normalized stabilizers with unsigned Lagrangians $L_i,L_j$, the Pauli expansions of their projectors give squared overlap zero if their signs disagree anywhere on $L_i\cap L_j$ and $|L_i\cap L_j|/2^n$ otherwise (sum the relative sign character on this group). In the nonzero case the preceding check applies to **every** member of the intersection. Therefore $|\langle s_i|s_j\rangle|^2\le\mu^2$ for $i\ne j$, with

| Orbit | Possible common unsigned words at nonzero overlap | $\mu^2$ |
|---|---|---|
| face | identity | $2^{-n}$ |
| square root, odd $n$ | identity and at most one nonidentity constant word (distinct axes anticommute) | $2^{1-n}$ |
| square root, even $n$ | at most all four constant words | $2^{2-n}$ |

Next suppose some column $s_1$ has a *positive* two-site check $Q=a_j a_k$ with $a=X$ or $Y$. In the face case independently twisting both sites also covers every positive $P_jP'_k$, $P,P'\in\{X,Y,Z\}$. Set $Q'=b_j b_k$ with $b$ the other letter in $\{X,Y\}$. These commute, and $QQ'=-Z_j Z_k$. The singlet $b_0$ has joint eigenvalues $(-,-)$ and is dark on $ff$. The joint $(-,+)$ sector is another Bell ray and is bright: its probability on $ff$ is $(1-u_a^2+u_b^2+u_z^2)/4=(1-u_a^2)/2>0$, using the prepared target direction $u$.

For another column with unsigned Lagrangian $L$, use lowercase for Pauli labels over $\mathbb F_2$. If neither $q'$ nor $q+q'$ is in $L$, there exists an $r_0\in L$ commuting with $q$ and anticommuting with $q'$. Otherwise $q'\in(L\cap q^\perp)^\perp=L+\langle q\rangle$. Let $R$ be this label with the sign fixing the other column. Its two-site restriction (ignoring the global sign) sends $b_0$ to a Bell ray $b_1$ in the bright $(-,+)$ sector. Apply $(I-R)/2$ then $\langle b_1|$. This kills the other column; it kills $s_1$ because $R$ commutes with $Q$ and $b_1$ has $Q$ eigenvalue $-1$. It sends $t_n$ to a nonzero multiple of $t_{n-2}$: the $Rt_n$ component vanishes against the translated singlet, whereas $t_n$ is bright. This is the forbidden elimination.

Thus each of the $K-1$ other columns must carry $q'$ or $q+q'$. There are only four signed slots. Each is a nonconstant word at $n>2$, so no two columns can occupy the same slot by the first elimination. Since every application has $K-1>4$, the original positive check $Q$ is impossible. The certificate checks this symplectic alternative on all 67 local subspaces of $\mathbb F_2^4$ and the Bell eigenvalues for all candidate local translations. In a stabilizer column a Hermitian Pauli expectation can only be $0,1,-1$; ruling out the positive check makes the expectation nonpositive.

## Second moment versus the Gram estimate

For each of the $h$ Bloch axes $w$ above, let $M_w=\sum_{j=1}^n w\cdot\sigma_j$. In $\sum_w M_w^2$ the one-site contribution is $hnI$. For face the two-site coefficients are all positive, and all nine Pauli pairs were ruled out as positive checks. For square root, $uu^\mathsf{T}+vv^\mathsf{T}=\mathrm{diag}(1,1,0)$, so only $XX$ and $YY$ occur. Consequently every column has $\langle\sum_w M_w^2\rangle\le hn$. The two endpoint products for $w$ have squared eigenvalue $n^2$ under $M_w^2$. Every other eigenvalue is at least $e=\min_{1\le j<n}(n-2j)^2$ (0 or 1). With $S$ the matrix of the $K$ normalized columns and $B=SS^\dagger$, summing the two sides gives

$$\operatorname{Tr}(AB)\le U=\frac{hK(n-e)}{n^2-e}.$$

On the other hand, $A,B$ are supported on $W$, and $P_W$ has rank $K$. Since $\operatorname{Tr}B=K$, Hilbert–Schmidt Cauchy–Schwarz gives

$$\operatorname{Tr}(AB)\ge d - \sqrt{\big(\operatorname{Tr}(A^2)-d^2/K\big)\,K(K-1)\mu^2}.$$

Indeed apply Cauchy–Schwarz to $A-(d/K)P_W$ and $B-P_W$; the squared norm of the latter is the sum of squared off-diagonal overlaps of the columns. This centering uses $A$ itself, not an assumption that its four endpoint rays are mutually orthogonal. The certificate demands $d>U$ and a strictly positive rational $(d-U)^2-(\operatorname{Tr}(A^2)-d^2/K)K(K-1)\mu^2$ at every induction step. It prints the actual gap or fails.

## Running the certificates

`python verify_challenge/cert_sqrtt_bell_moments.py` reruns the exact Galois census giving floors 5 and 6 at $n=4,5$. Applying the two-copy increment alternately on each parity gives $\chi(\sqrt T^{\otimes n})\ge n+1$ for $6\le n\le10$. The six-copy result recovers the earlier attested value by a different, fully rerunnable argument. For example $n=6,K=6$ gives $U=2$ and squared gap $81/64$.

`python verify_challenge/cert_qubit_t_bell_moments.py` replays `cert_qubit_face5_exact.py`, giving $\chi(f^5),\chi(f^6)\ge6$ independently of the older attestation. Its shortcut is that every five-qubit stabilizer has a weight-four Pauli check (see the purity/counting argument at the top of the base file). An independent local Clifford on each site and a permutation make this a signed `ZZZZI`. On the opposite parity branch at most four columns survive. The program regenerates every four-column cover of the two projected Gaussian target coefficients, and tests all phased-Pauli lifts of every orbit, allowing an unseen fifth stabilizer. Neither parity admits a lift; the six-copy floor follows by projection. The finite-field completeness argument, orbit counts, and planted positive control are documented with the code. The two-copy Bell increment now gives $\chi(f^7),\chi(f^8)\ge8$ and $\chi(f^9),\chi(f^{10})\ge10$. For example $n=7,K=7$ gives squared gap $51/64$. These are finite-copy lower bounds, not changes to upper-bound exponents or claims to close an open higher-copy cell.

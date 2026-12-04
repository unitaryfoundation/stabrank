# Bell contractions in a fixed-parity magic cat

We prove **$\chi(\mathrm{cat}_9)\ge8$ and $\chi(\mathrm{cat}_{10})\ge8$**. A rank-one trace estimate first gives floors 7 and 8; a sharper estimate on the Gram matrix of an operator annihilating the cat raises the nine-qubit floor to 8. Run `python verify_challenge/cert_cat_bell_moments.py` to replay the seven-qubit exclusion and the exact checks below. This adapts the [shared-Pauli and local Bell argument for the H orbit](../h7_h9_bell/proof.md). Two differences are essential: a contraction must work on **both** product components, and only **one** endpoint ray lies in the chosen parity sector.

## Target and base

Write $\omega=e^{i\pi/4}$, $t=(|0\rangle+\omega|1\rangle)/\sqrt2$, and $u=Zt$. They are orthonormal. For $s=\pm1$ put
\[
 c_{n,s}=(t^{\otimes n}+s u^{\otimes n})/\sqrt2,\qquad D=Z^{\otimes n}.
\]
$Dc_{n,s}=s c_{n,s}$. The $+$ cat is the challenge target: each even-weight amplitude is $2^{(1-n)/2}i^{|x|/2}$ and each odd-weight amplitude vanishes. The Clifford $C=(X+Y)/\sqrt2$ has $Ct=t$, $Cu=-u$; it conjugates $(X,Y,Z)$ to $(Y,X,-Z)$. Applying $C$ on **one** site exchanges the normalized sign cats, so their stabilizer ranks coincide. In particular we need no independent lower-bound assumption in the odd sector.

The runner calls `verify_base` from the [eight-qubit verifier](../../verify_challenge/cert_cat_m8_pauli.py), not just its eight-qubit claim. This regenerates the signed-Pauli **seven**-qubit rank-five exclusion in a fresh temporary directory (Python with the challenge dependencies and a C++17 compiler). The [independent seven-qubit certificate](../../verify_challenge/cert_cat_m7_rank5_exact.py) gives the same base. Also $(I\otimes\langle0|)c_{8,s}=c_{7,s}/\sqrt2$, since $\langle0|t\rangle=\langle0|u\rangle=1/\sqrt2$. A stabilizer postselection maps each term to an unnormalized stabilizer or zero; thus both seven- and eight-qubit floors are $r=6$.

For $n=9,10$ suppose $c_{n,s}$ has stabilizer rank at most $K$, with $K$ as in the table below. Project its spanning atoms by $(I+sD)/2$, discard zeros and dependencies, and normalize. Pad this list to exactly $K$ independent stabilizers in the same sector using computational-basis rays of parity $s$; they span this $2^{n-1}$-dimensional space. Call the resulting columns $v_i$ and their span $W$. Arguments ruling out an atom or a pair apply also to padding atoms: all that matters is that the whole list still spans the target.

## A shared check and its two-site test

Suppose a signed Pauli $P$ fixes two columns. Exclude for now the unsigned words $I^{\otimes n}$ and $Z^{\otimes n}$. Pick sites $j,k$ with unequal letters. For a constant $X$ or $Y$ word, first conjugate the entire putative span by a one-site $C$; the word now has unequal letters and the target is the other sign cat. Denote the new sign again by $s$.

Let $R=P_j\otimes P_k$ be the unsigned local restriction and $d=(|01\rangle-|10\rangle)/\sqrt2$ the singlet. The Pauli-translated Bell ray $b=Rd$ has a definite $ZZ$ eigenvalue $\eta=\pm1$ (a Pauli translation preserves or reverses parity). For $f=t,u$, $\langle b|R|ff\rangle=\langle d|ff\rangle=0$. But $\alpha=\langle b|tt\rangle\ne0$: the one-qubit vectors $P_jt$ and $P_kt$ are nonparallel, since $P_jP_k$ is proportional to a nonidentity Pauli and $t$ is not its eigenvector. Crucially $\langle b|uu\rangle=\eta\alpha$, including the **phase**, not just the magnitude. Consequently
\[
 (\langle b|_{jk}\otimes I)\,(I-P)c_{n,s}/2=(\alpha/2)c_{n-2,s\eta}.
\]
This map kills both fixed columns. It sends any stabilizer to a stabilizer or zero: its two steps are Pauli postselection and contraction with a stabilizer bra (Clifford-decode the bra and postselect in the computational basis). At most $K-2<r$ columns would span a nonzero sign cat at $n-2$, impossible. Thus **no signed check** is shared except identity and $sD$.

Let $L_i$ be each column's unsigned Pauli stabilizer, a Lagrangian subspace of $\mathbb F_2^{2n}$. Expanding each rank-one projector as the sum of its signed stabilizers divided by $2^n$, trace orthogonality of distinct Pauli labels gives
\[
 |\langle v_i|v_j\rangle|^2=\begin{cases}2^{-n}|L_i\cap L_j|&\text{if signs agree on the intersection},\\0&\text{otherwise}.\end{cases}
\]
The ratio of the two sign conventions is a character on the intersection: if it is nontrivial the sum cancels. For $i\ne j$ a nonzero overlap therefore has intersection exactly $\{0,D\}$ in unsigned notation. In particular the squared coherence bound is $\mu^2=2^{1-n}$, **not** $2^{-n}$.

## No positive equatorial two-site check

Suppose some column $A$ is fixed by $+Q=a_j b_k$, $a,b\in\{X,Y\}$. Independently twist the two sites by $C$ as needed to align $Q$ to $XX$; this introduces no sign on $Q$ and only changes the sign of the target cat if the number of twists is odd. Work in this frame. Take $Q'=YY$ on the same sites. They commute and $QQ'=-Z_jZ_k$. The singlet $b_0=d$ is the joint $(-,-)$ ray for $Q,Q'$ and is dark on both $tt$ and $uu$. The $(-,+)$ ray is bright on $tt$, with probability $1/4$: its projector is $(I-Q)(I+Q')/4$, and on $tt$ the expectations of $Q,Q',QQ'$ are $1/2,1/2,0$. Both joint eigenrays have fixed local parity.

Consider a second column $B$ with unsigned stabilizer $L=L^\perp$. In the binary symplectic notation let $q,q'$ be the labels of $Q,Q'$. If neither $q'$ nor $q+q'$ lies in $L$, there is some $r_0\in L$ commuting with $q$ and anticommuting with $q'$. Otherwise $q'\in(L\cap q^\perp)^\perp=L+\langle q\rangle$, contradicting the assumption. Choose the signed representative $R$ of $r_0$ fixing $B$ and put $b_1=R_{jk}b_0$, ignoring the global sign in its two-site restriction. Its eigenvalues are $(-,+)$, so it is bright and has definite parity $\eta$ (in this aligned frame, $+1$).

Now apply $(I-R)/2$ followed by $\langle b_1|_{jk}$. It kills $B$. It also kills $A$: both $A$ and $RA$ have $Q$ eigenvalue $+1$, whereas $b_1$ has $Q$ eigenvalue $-1$. For each $f=t,u$, $\langle b_1|R_{jk}|ff\rangle=0$ by darkness of $b_0$. On the untranslated terms $\langle b_1|uu\rangle=\eta\langle b_1|tt\rangle$ by parity, so the target again goes to a **nonzero** multiple of $c_{n-2,s\eta}$. This is the forbidden two-column elimination.

Every one of the $K-1$ other columns must therefore carry $q'$ or $q+q'$. Assign it one such label with its sign. There are only four signed slots; neither label is identity or global parity since $n>2$. The shared-check result allows at most one column per slot. Both applications have $K-1>4$, so $A$ cannot exist. Undoing the twists, no column has a positive check from **any** $\{X,Y\}_j\{X,Y\}_k$.

The verifier checks the Bell contractions exactly in $\mathbb Z[\omega]$ for all 12 unequal letter pairs and for all allowable local translations of each of the four positive equatorial checks. It checks the symplectic alternative on all 67 subspaces of the two-site label space $\mathbb F_2^4$: a supported label lies in $L$ precisely when it commutes with the entire two-site image of $L$.

## Second moment versus the rank-one Gram bound

Put $M=\sum_j C_j$. Each $C_j^2=I$, and $2C_j C_k$ is the sum of the four positive equatorial two-site Pauli words. A Hermitian Pauli on a stabilizer state has expectation $0,1$ or $-1$; $+1$ was just excluded for these words. Hence $\langle v_i|M^2|v_i\rangle\le n$.

At minus weight $w$ in the local $(t,u)$ basis the squared eigenvalue is $(n-2w)^2$. Let $P_{\rm end}$ project onto the orthogonal product endpoints $t^{\otimes n},u^{\otimes n}$. Every other squared eigenvalue is at least $e=1$ for odd $n$, $e=0$ for even $n$. Thus $M^2\succeq eI+(n^2-e)P_{\rm end}$. Global parity exchanges the endpoints, so on the sector containing the columns, $P_{\rm end}$ acts as the rank-one projector $P=|c_{n,s}\rangle\langle c_{n,s}|$; we do **not** assert that both product endpoints are in $W$.

Set $B=\sum_i |v_i\rangle\langle v_i|$. The moment bound gives
\[
 \operatorname{Tr}(PB)\le U=\frac{K(n-e)}{n^2-e}=\begin{cases}K/(n+1)&n\text{ odd},\\K/n&n\text{ even}.\end{cases}
\]
For the converse let $P_W$ project onto $W$. Since $P\le P_W$, $B$ is supported on $W$, and $\operatorname{Tr}B=K=\operatorname{rank}P_W$,
\[
 \operatorname{Tr}(PB)=1+\operatorname{Tr}[(P-P_W/K)(B-P_W)]\ge1-(K-1)\mu.
\]
Indeed, the first centered factor has squared Frobenius norm $1-1/K$, while the second has squared norm $\operatorname{Tr}B^2-K=\sum_{i\ne j}|\langle v_i|v_j\rangle|^2\le K(K-1)\mu^2$.

The upper bounds below are strictly less than one. Subtracting the squared Gram error from $(1-U)^2$ then gives a strictly positive rational in both cases:

| $n$ | $r$ at $n-2$ | excluded $K$ | $\mu^2$ | $U$ | $(1-U)^2-(K-1)^2\mu^2$ |
|---:|---:|---:|---:|---:|---:|
| 9 | 6 | 6 | $1/256$ | $3/5$ | $399/6400$ |
| 10 | 6 | 7 | $1/512$ | $7/10$ | $63/3200$ |

This contradicts the assumed spans, including smaller ones by padding. These unweighted estimates do **not** exclude seven atoms at $n=9$: the lower trace bound is $5/8$, below the upper bound $7/10$.

## Seven atoms at nine sites: use a weighted Gram matrix

Set $n=9$, $K=7$, $r=6$. The two-column elimination and four-slot results still apply ($K-2=5<6$, $K-1=6>4$). For $m=\binom n2$ define
\[
 F=\frac1m\sum_{j<k}(I-C_j C_k).
\]
Each summand kills $c_{n,s}$: the two single-site twists preserve both product components with sign $+1$. If $S$ has columns $v_i$ and $Sx=c_{n,s}$, then $S^\dagger F Sx=0$ with $x\ne0$. Yet each diagonal entry of this matrix is at least 1 by the absence of positive equatorial checks. We prove strict diagonal dominance, treating the two kinds of column pairs separately. This does **not** require a smaller entrywise bound on the unweighted Gram matrix.

### Nonorthogonal columns cannot have four simultaneous minus signs

Take two distinct columns $A,B$ with $g=\langle A|B\rangle\ne0$. Since $L_A\cap L_B=\langle D\rangle$, $L_A+L_B=D^\perp$: both sides have binary dimension $2n-1$ and every stabilizer here commutes with parity. For any Hermitian parity-preserving Pauli $Q$ define the transition amplitude ratio $w(Q)=\langle A|Q|B\rangle/g$. Factor $Q=\gamma R T$ with $R$ a signed stabilizer of $A$, $T$ one of $B$, and $\gamma\in\{1,i,-1,-i\}$. Such a factorization exists by the sum-of-spaces identity, and $w(Q)=\gamma$. In particular, $w(Q)=-1$ gives $RT=-Q$; $R,T$ commute since the product is Hermitian, and $R|B\rangle=-Q|B\rangle$.

Fix two sites. Let $(Q,Q')$ be either $(XX,YY)$ or $(XY,YX)$ there. As in the local test, the joint $(-,-)$ Bell ray $b_0$ is dark on both product components; twist the singlet by $I\otimes C$ for the mixed pair. Suppose $w(Q)=-1$. We claim that the factor $R$ above must commute with $Q'$. Otherwise $R$ commutes with $Q$ but anticommutes with $Q'$, so $b_1=R_{jk}b_0$ lies in the bright $(-,+)$ sector. Apply $(I-R)/2$ followed by $\langle b_1|_{jk}$. This kills $A$. It also kills $B$ because $(I-R)B=(I+Q)B$ and $\langle b_1|Q=-\langle b_1|$. On the cat it is exactly the previously checked bright/dark contraction, giving a nonzero sign cat on $n-2$ qubits. This is a forbidden elimination, proving the claim. The same reasoning holds after exchanging $Q,Q'$.

If **both** ratios equal $-1$, write $Q'=-R'T'$ for the second factorization. The claim (with labels exchanged) says $R'$ commutes with $Q$, hence
\[
 w(QQ')=-\langle A|Q R'T'|B\rangle/g=-w(Q)=1.
\]
But $XX\cdot YY=-ZZ$ and $XY\cdot YX=+ZZ$. Four simultaneous $-1$ ratios would require both $w(-ZZ)=1$ and $w(+ZZ)=1$, an impossibility. This signed-product distinction is needed; unsigned Pauli arithmetic alone would miss it.

Thus for each site pair, with the sum over $Q=XX,XY,YX,YY$,
\[
 |\langle A|(I-C_jC_k)|B\rangle|^2=|g|^2\left|1-\tfrac12\sum_Q w(Q)\right|^2\le\tfrac{13}{2}\mu^2.
\]
The maximum over Gaussian units not all $-1$ is attained by three $-1$'s and one $\pm i$; the checker enumerates all 255 tuples. Averaging and the triangle inequality give the same upper bound on $|\langle A|F|B\rangle|^2$.

### Orthogonal columns: average over site pairs

For $\langle A|B\rangle=0$ the relative sign character on $L_A\cap L_B$ is nontrivial. Its kernel is exactly $\{I,D\}$ by the shared-check argument, so the intersection has size **four**. Fix a Pauli label $H$ there on which the signs disagree. Pauli translation $B\mapsto Q B$ does not change its unsigned stabilizer. Thus $|\langle A|Q|B\rangle|$ is zero or $\sqrt2\,\mu$ by the projector formula, and can only be nonzero if $Q$ anticommutes with $H$.

For any assignment $a_j\in\{X,Y\}$ at every site, let $h$ count the sites where $a_j$ anticommutes with $H_j$. Precisely $h(n-h)\le\lfloor n^2/4\rfloor$ unordered pairs have $a_j a_k$ anticommuting with $H$. Averaging uniformly over all assignments counts each local letter pair with probability $1/4$; at most $4\lfloor n^2/4\rfloor$ of the $4m$ probes can contribute. Since $g=0$, the identity term of $F$ contributes nothing, and
\[
 |\langle A|F|B\rangle|\le\sqrt2\,\mu\,\frac{4\lfloor n^2/4\rfloor}{2m}.
\]
At $n=9$ the squared bound is $(200/81)\mu^2$, smaller than $(13/2)\mu^2$. The checker also counts probes directly over every possible word type for $H$.

### Contradiction

Every off-diagonal entry of $S^\dagger FS$ has squared magnitude at most $(13/2)/256$. The squared maximum row sum of off-diagonal magnitudes is therefore at most $6^2(13/2)/256=117/128<1$. With diagonals at least 1, no nonzero kernel vector is possible (take a coordinate of $x$ of maximal modulus). This excludes $K=7$, and hence gives **$\chi(\mathrm{cat}_9)\ge8$**. As a separate check on the ten-qubit consequence, $\langle0|c_{10,s}=c_{9,s}/\sqrt2$ also transfers this improved floor.

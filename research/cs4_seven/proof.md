# A seven-column obstruction for four controlled-S states

Natsuki Yamaguchi (Copull) | https://copull.ai

Let $f=(1,1,1,i)^T/2$. We prove $\chi(f^{\otimes 4})\ge 8$, allowing entanglement across all four blocks and arbitrary complex coefficients.

We use [Yuchen Liu's three-copy theorem](../../bounds/CS-m3-lower-6.json), $\chi(f^{\otimes 3})\ge 6$, as a previously established lemma. Its [proof](../cs_cube_lower_six/README.md) and [independent replay](../../verify_challenge/cert_cs_cube_lower_six.py) are already in the repository. Our [certificate](../../verify_challenge/cert_cs4_seven.py) recomputes all finite facts used below. It does not rerun the three-copy proof or read any saved enumeration.

The elimination argument follows [Mizar-107's four-copy proof](../cs_m4_bell/proof.md). The stronger input now allows seven columns. A bound by the sum of absolute values would lose the last step. We retain only the real or imaginary character of each transition. This reduces the local calculation to sixteen binary forms.

## 1. Two columns cannot be lost

Assume a span of at most seven stabilizer rays contains the target. Normalize a basis and extend it to seven independent rays with computational basis vectors if needed. Write its matrix as $S$. Any map preserving stabilizers up to scale or zero and sending the target to a nonzero multiple of $f^{\otimes 3}$ must leave at least six columns. We use Pauli outcome projections and contractions against two-qubit stabilizer bras. These preserve stabilizers up to scale or zero. Indeed, a Pauli measurement either has a deterministic outcome or replaces an anticommuting generator after clearing that commutator from the others. A stabilizer bra can be decoded to a computational bra by a Clifford and then measured.

Use Hermitian Paulis $P(x,z)=i^{|x\mathbin{\&}z|} X^x Z^z$ where the exponent counts positions with two ones. The commutator sign is $(-1)^{[u,v]}$, with $[u,v]=x_u\cdot z_v+z_u\cdot x_v$ over $\mathbb F_2$. A check is a signed Pauli fixing a ray representative with eigenvalue $+1$. Its unsigned labels form a maximal isotropic space $L=L^\perp$.

The function **rays** generates the four point rays, the six lines with four relative phases each, and the 32 full planes with phase $i^{a x+b y+2cxy}$. In **local_tests**, six of the sixty rays are dark, meaning their inner product with $f$ vanishes. For each nonidentity local Pauli $P(u)$ there is a dark $b_0$ with $b=P(u)b_0$ bright.

If a nonidentity signed check $R$ fixes two columns, choose a block carrying its nonidentity factor $P(u)$. Apply $(I-R)/2$ followed by $\langle b|$ there. Both columns vanish. The second summand on the target vanishes because $\langle b|P(u)f\rangle=0$, and the first leaves a nonzero multiple of $f^{\otimes 3}$. Thus no pair shares a nonidentity signed check.

## 2. Positive local checks are absent

Work on one fixed block. By **local_tests** the twelve labels $u$ with $x_u\ne 0$ have expectations $\epsilon_u/2$ on $f$, where $\epsilon_u=\pm1$. All other nonidentity expectations vanish. Consequently
$$
 H=8(I-|f\rangle\langle f|)=6I-\sum_{x_u\ne 0}\epsilon_u P(u)
$$
on the block, tensored with identity elsewhere. It kills the target.

Suppose a column $A$ has the check $\epsilon_u P(u)$ on this block. For each such signed check **local_tests** finds a dark ray $b_0$ with opposite eigenvalue and an independent commuting Pauli $P(v)$ fixing its line. For every $r$ with $[r,u]=0$ and $[r,v]=1$, $P(r)b_0$ is bright.

For any other column $B$, embed $u,v$ in the full label space. If neither $v$ nor $u+v$ belongs to $L_B$, then $v\notin L_B+\langle u\rangle=(L_B\cap u^\perp)^\perp$. There is a check $R$ of $B$ commuting with $P(u)$ whose local label $r$ satisfies $[r,v]=1$. Project onto $(I-R)/2$ and contract against $P(r)b_0$. This kills $B$ by projection and $A$ by the opposite local eigenvalue, since the projection commutes with $P(u)$. As in Section 1 the target survives. Hence every other column must carry $v$ or $u+v$ with some sign. Six columns cannot occupy four distinct signed slots.

The expectation of a Hermitian Pauli on a stabilizer is zero or a sign. We just excluded every positive contribution to the subtracted sum, so each diagonal entry of $S^\dagger H S$ is at least 6.

## 3. Transition bounds from polarization

For columns $A,B$ let $L,M$ be their unsigned labels. Expanding their projectors as $2^{-8}$ times the sum of their checks gives
$$
 |\langle A|B\rangle|^2=2^{-8}\sum_{h\in L\cap M}\sigma_A(h)\sigma_B(h).
$$
The relative sign is a character. Its kernel is trivial by Section 1. Thus the intersection is zero, or is a line on which the checks disagree.

For a line spanned by $h$, the columns are orthogonal. Translating $B$ by a block Pauli switches the disagreement precisely when that Pauli anticommutes with $h$. Each surviving overlap has magnitude $\sqrt{2}/16$. At most eight probes anticommute with any given local restriction of $h$, giving $16^2|\langle A|H|B\rangle|^2\le128$.

For zero intersection put $g=\langle A|B\rangle$, of magnitude $1/16$. Split any embedded block label $u$ uniquely as $l(u)+m(u)$ in $L\oplus M$. The corresponding two signed checks multiply to $P(u)$ up to a fourth root of unity. Therefore
$$
 w(u)=\langle A|P(u)|B\rangle/g\in\{1,-1,i,-i\}.
$$
Squaring the product of the checks shows that $w(u)^2=(-1)^{q(u)}$ with $q(u)=[l(u),m(u)]$. By linearity and isotropy, $q(u+v)+q(u)+q(v)=[u,v]$. Subtracting $x\cdot z$ leaves a linear form on four bits. This accounts for all sixteen patterns, regardless of the signs in the original checks.

If $j$ probes are imaginary then the real part of $\langle A|H|B\rangle/g$ has absolute value at most $18-j$ and the imaginary part at most $j$. The function **dominance** checks every linear form and proves
$$
 16^2|\langle A|H|B\rangle|^2\le\max_j((18-j)^2+j^2)=212.
$$

## 4. Contradiction and controls

The strict row margin after squaring and clearing denominators is
$$
 (16\cdot6)^2-6^2\cdot212=1584>0.
$$
A kernel vector with a largest nonzero coordinate is impossible by the triangle inequality in that row. Yet $Sc=f^{\otimes 4}$ would give $S^\dagger H S c=0$ with $c\ne0$. This proves the claimed lower bound. The existing nine-term upper witness leaves the rank-eight case undecided.

The function **positive_control** tests the [three-term two-copy identity](../../bounds/CS-m2-upper-3.json) on all sixteen entries, and distinguishes controlled-Z from controlled-S on the full plane. The script also checks that discarding the real/imaginary information would fail the row test. All checks use integers. Run it from the repository root with Python on verify_challenge/cert_cs4_seven.py.

The companion [Copull proof collection](https://github.com/copull-ai/proofs) is the intended home for a separate Lean 4.36.0 treatment of the arithmetic and restriction lemmas. This submission claims the exact certificate tier and has no dependency on that collection.

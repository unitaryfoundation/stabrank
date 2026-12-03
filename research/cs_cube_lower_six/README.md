# Three controlled-S states have exact stabilizer rank six

Yuchen Liu, School of Physics, Peking University, Beijing 100871, China.

The target is $|CS\rangle=(1,1,1,i)^T/2$. The lower bound allows arbitrary complex coefficients and arbitrary pure six-qubit stabilizer states, including entanglement across the three copies. The exact six-term upper witness already on the board matches this lower bound. Page numbers below refer to the 29-page standalone manuscript dated 1 December 2026. [Manuscript PDF](https://github.com/xiaoxiaoy0819/cs-stabilizer-rank/releases/download/cs3-2026-12-01/CS3-exact-rank-2026-12-01.pdf) · [Upper witness](../../bounds/CS-m3-upper-6.json) · [Lower-bound entry](../../bounds/CS-m3-lower-6.json)

## Proof and evidence

| Step | Mathematical argument and finite result |
|---|---|
| Signed Pauli measurement | Two terms fixed by the same signed nonidentity Pauli vanish in its opposite outcome. Of 8,190 such outcomes, 8,136 yield rank at least four. The other 54 have intrinsic rank three, yet at least four original indices must survive. The 18 $Z$ cases follow from the incompatible weighted magnitudes. The 36 $X$ cases reduce to 18 exact orbit matches with zero solutions. Hence every pair of columns has overlap modulus 0 or $1/8$. [Main lemma](out/pairwise-pauli.md) · [Inheritance and Z cases](out/two-full-terms-audit.md) · [X cases](out/local-pauli-visibility-analytic.md) |
| First anchor | Enumerate all 315,057,600 six-qubit rays. A Gram bound first gives fidelity at least $1/10$ (418,472 rays, 44 orbits). The exact phase and lattice test raises it to $29/256$ (201,896 rays, 32 orbits). [Proof and finite tests](out/low-fidelity-gram.md) |
| Second anchor and pair classes | Project away the first ray. The residual forces a second column above an integer threshold. The 32 first representatives have 376,001 tagged second choices. Removing 102,222 with a common signed stabilizer leaves 273,779. The group fixing each first ray reduces these to 13,187 ordered pairs. [Selection inequality and orbit coverage](out/full-second-anchors.md) |
| Joint Pauli exclusion | Two signed commuting checks kill both anchors. Nine decoded four-qubit targets have rank at least four. Physical checks transport those exclusions to 13,186 pairs, leaving row 5735. [Field arithmetic](out/pauli-branch-four.md) · [Signed-subgroup receipts](code/double_pauli/physical_audit.md) |
| Last pair | For the constant column and the three-edge graph column, the coefficient constraints leave 564 pairs. Six three-qubit tests leave 129, 92, 27, 9, 6 and 5. A four-qubit test excludes each of the five. [Two-qubit constraints](out/last-pair-two.json) · [Three-qubit cuts](out/last-pair-three.json) · [Final five](out/last-pair-four.json) |

## The 54 single-block outcomes

The sign of a shared stabilizer determines which outcome kills both columns. For example, two columns fixed by $+X\otimes I$ disappear in the **negative** outcome. The resulting target has rank three. To derive a contradiction one must keep the same five original coefficients across both outcomes. Lemma 3.2 (pp. 4–5) does this before proportional projected terms are combined. [Signed outcomes and the overlap lemma](out/pairwise-pauli.md) · [Physical branch counts](out/pauli-branch-four.json)

| Step | Where to check the argument | Finite input or output |
| --- | --- | --- |
| Inherit the auxiliary factor | For the two-copy target $T$ and an auxiliary stabilizer $h$, each term of a three-term representation of $h\otimes T$ factors on $h$. Fixing the measured bit leaves one auxiliary qubit in both applications, as in Lemma A.2 (p. 15). The repository proof allows any number of auxiliary qubits for this same $T$. [Inheritance proof](out/two-full-terms-audit.md) | The 16 optimal weighted triples have one point column and two full-support columns each. The 32 full-support rays have distinct projective Pauli orbits. [Weighted triples](out/double_triples_full.json) · [Transport and orbit checks](code/cert_cs3_six.py) |
| Exclude the 18 signed $Z$ outcomes | If only three indices survive, a companion term must occur in an optimal triple in a complementary contraction. Its nonzero modulus would lie in both $2M$ and $\sqrt{2}M$, where $M=\{2,1/\sqrt{2}\}$ refers to weighted entries of the unnormalized two-copy target. The sets are disjoint. See Lemma 3.2 (p. 4). [Incidence and modulus argument](out/two-full-terms-audit.md) | [Exhaustive two-copy enumeration](code/copy_product/check_all_anchors.cpp) · [Enumerated triples](out/all_anchors.txt) |
| Exclude the 36 low-probability $X$ outcomes | The same coefficients in the two rows force equation (3) (p. 5). Appendix A.3 and Table 4 (p. 16) list every compatible shared position for that equation. [Derivation of the matching equation](out/local-pauli-visibility-analytic.md) | The integer matcher checks 18 position pairs, finds zero matches, and recovers its planted positive control. [Matcher](code/local_pauli_visibility.py) · [All 18 records](out/local-pauli-visibility.json) |

To reproduce just the last row, run `python -B research/cs_cube_lower_six/code/local_pauli_visibility.py` from the repository root. Compare `compatible_shared_choices`, `hits`, `positive_control`, and the individual `records` with the linked output. For a fresh reconstruction of the two-copy triples and the complete six-qubit result, use the full verifier command below.

## Why the last test covers arbitrary coefficients

Write $k(x)$ for the number of blocks equal to $11$, and $V(x)=i^{k(x)},\ A(x)=1,\ B(x)=(-1)^{k(x)}$. Start with arbitrary $c,d\in\mathbb C$ in $V=cA+dB+R$. A putative five-term expression leaves $R$ in a span of at most three stabilizers. Two stored stabilizer contractions kill $A$ and each gives a two-qubit target $v_j-dw_j$. Every set of at most three two-qubit stabilizers is contained in a hyperplane spanned by three independent dictionary rays. The 60-ray dictionary gives 1,500 such hyperplanes. For each annihilator $n$ with $nw_j\ne0$, the only possible $d$ is $nv_j/nw_j$. In each contraction no annihilator kills both vectors. The two resulting 555-element sets intersect in $D$, of size 356 including zero.

The antiunitary $J=B K$ (diagonal multiplication by $B$ after complex conjugation) fixes $V$ and interchanges $A,B$. Applying it to the entire equality gives $V=\overline d A+\overline c B+JR$. Thus $\overline c\in D$ and $d\in D$. The Gram bound $G\succeq I/2$ bounds the squared norm of all five normalized coefficients by two. Taking inner products with the two normalized anchors and using Cauchy–Schwarz and the pairwise bound gives
$$
\max\left(\left|c+d/8-(18+26i)/64\right|^2,
          \left|d+c/8-(18-26i)/64\right|^2\right)
\le (3/64)(2-|c|^2-|d|^2).
$$
The optional preliminary single-coefficient inequality in the driver applies the same argument with four other columns and factor $4/64$. All comparisons include equality. Exact rational tests leave the recorded 564 ordered pairs. Each subsequent contraction takes a stabilizer to a stabilizer ray or zero. The finite-field **exclusion** for the three-qubit steps uses only ray minors; each of the final five four-qubit exclusions is checked on its primitive target. [Coefficient constraints](code/last_pair_certificate.py) · [Three-qubit sieve](code/last_pair_three.py) · [Final exact tests](code/last_pair_four.py) · [Rank-lifting lemma](out/pauli-branch-four.md)

## Reproducing the result

In a complete repository checkout, use Python 3.11 or later with NumPy, SymPy, jsonschema, and a C++17 compiler. Leave Python assertions enabled. Run from the repository root.

~~~sh
python verify_challenge/validate_bounds.py bounds/CS-m3-lower-6.json
python verify_challenge/stabrank_verify.py bounds/CS-m3-lower-6.json
python verify_challenge/stabrank_verify.py bounds/CS-m3-upper-6.json
~~~

The lower script recompiles its helpers, regenerates the candidate lists, checks the signed Pauli witnesses and replays the final rank decisions. A retained prefix report includes source and input hashes, counts, and timings by stage. For a full run with saved intermediate results, give the entry script a new scratch directory using `--work`. The GitHub fork workflow stages new certificate entry points separately from their research directories. Maintainers can verify this multi-file contribution in the reviewed full checkout. [Prefix report](out/prefix-replay.json) · [Evidence guide](out/prefix-replay.md) · [Upstream submission rules](https://github.com/unitaryfoundation/stabrank/blob/f705ca44a5cf5f73d588df9973a4eacf26a1f69b/CONTRIBUTING.md#submitting)

## Computation and attribution

The discovery ledger records 16 research attempts through the first completed bound (10 unsuccessful, five partial and one successful). The first recorded research run began at 03:38:31 UTC on 30 November 2026 and the first complete verification was recorded at 10:10:52 UTC, about 6.54 elapsed hours including gaps. These counts group internal process launches by research attempt. Local search and replay used an arm64 Mac without a GPU. Aggregate discovery CPU core-hours across all attempts were not metered. The optional numeric discovery CPU entry is omitted for that reason.

For the 2 December certificate revision a complete replay took 105.22 seconds wall time and 101.17 CPU seconds (user plus system, about 0.0281 core-hours). The original maintainer reported 160 seconds for direct replay and 157 seconds through the upstream verifier. The current submission uses the upstream default of 900 seconds. A complete hosted-runner timing is unavailable under the fork staging policy. [Maintainer's timing and review](https://github.com/unitaryfoundation/stabrank/pull/208#pullrequestreview-6138547876)

Yuchen Liu selected the question and directed the research. OpenAI Codex developed the mathematical reductions, search code and manuscript. The recorded unattended research model was `gpt-6.2-astra`. The code, proof notes and challenge data in this contribution use the repository's Apache-2.0 license.

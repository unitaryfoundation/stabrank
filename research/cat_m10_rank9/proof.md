# Exact lower bound $\chi(\mathrm{cat}_{10}) \ge 9$

This note documents the exact computer-assisted proof that the ten-qubit magic cat state
$$
|\mathrm{cat}_{10}\rangle = \frac{|T\rangle^{\otimes 10} + |T_\perp\rangle^{\otimes 10}}{\sqrt{2}}
\propto \sum_{\substack{x \in \mathbb{F}_2^{10} \\ |x|\text{ even}}} i^{|x|/2} |x\rangle
$$
has stabilizer rank $\chi(\mathrm{cat}_{10}) \ge 9$. Combined with the nine-term upper bound in `bounds/cat-m10-upper-9.json` (gluing two copies of $|\mathrm{cat}_6\rangle$ via $\langle \mathrm{cat}_2|$), this settles $\chi(\mathrm{cat}_{10}) = 9$ and shows that the contraction exponent $\log_2 \chi(\mathrm{cat}_{10})/(10 - 2) = \log_2(3)/4$ cannot be improved at ten qubits.

Full manuscript and companion verification archive: Dev D. Goyal, *Exact stabilizer ranks of the ten-qubit magic cat and three CCZ states*, Zenodo [10.5281/zenodo.25143695](https://doi.org/10.5281/zenodo.25143695).

## Proof outline and verification map

Every arithmetic step in `verify_challenge/cert_cat_m10_rank9.py` uses exact integer and Gaussian-integer ($\mathbb{Z}[i]$) arithmetic with no floating-point margins and no stored search outputs.

1. **Target convention check** (`cert_cat_m10_rank9.py:_check_target_matches_challenge`).
   Confirms entry-by-entry that `catket(10)` in `ket.hpp` matches `stabrank_verify.target_vector("cat", 10)` up to the global factor $2^{-9/2}$.

2. **Six- and eight-qubit bases and Gram-matrix reductions** (`cat_prep.py:run_six_site_triples`, `stage_base.cpp:base8_mod`, `stage_base.cpp:realgram_mod`).
   - Classifies all 3,968 candidate rays and all 16 optimal three-term decompositions of $|\mathrm{cat}_6\rangle$ (using 48 distinct rays) over $\mathbb{Z}[i]$; checks that both phase rotations have empty intersection with the used rays.
   - Re-verifies $\chi(\mathrm{cat}_8) \ge 6$ by enumerating all minimal three-term slices after one Pauli measurement and ruling out every two-term completion on the opposite branch.
   - Checks the exact real Gram-matrix cases (`realgram_mod`) used to force shared non-identity checks commuting with parity $D = Z^{\otimes 10}$.

3. **Shared checks and commuting-pair census** (`cat_prep.py:run_patterns`, `stage_base.cpp:census_mod`, `cat_prep.py:run_prepare`).
   - Assume for contradiction that $|\mathrm{cat}_{10}\rangle = \sum_{j=1}^8 c_j v_j$. By minimality, $D = Z^{\otimes 10}$ fixes every term $v_j$, so all Pauli checks are read on nine logical qubits modulo $D$.
   - The Gram-matrix argument forces a shared check $p$ with at most six flips and a second commuting shared check $q$ (forming a joint target $(I+p)(I+q)|\mathrm{cat}_{10}\rangle$ of rank at most four).
   - `run_patterns` enumerates all 2,800 symmetry representatives of commuting pairs $(a, b)$ on the even subspace (retaining both local twist parities).
   - `census_mod` computes the exact Pauli spectrum of every projected state $(I+a)(I+b)|\mathrm{cat}_{10}\rangle$ and partitions the 274 kept representatives (`keep.txt`) into 6-qubit (`all6.txt`) and 7-qubit (`n7.txt`) cases plus the remaining pairs (`more.txt`).

4. **Four-term classification and plane orbits** (`stage_four.cpp:run_four`, `cat_prep.py:run_split`).
   - `run_four` classifies which projected targets admit a three- or four-term exact stabilizer decomposition (`all6a.expected`, `four7a.expected`, `more.expected`).
   - `run_split` identifies the unshared six-qubit cases (`n6b.txt`), computes the orbits of permitted second checks (`orients.txt`, `permits.txt`), selects the 52 quartet-catalog jobs (`jobs.txt`), and enumerates all 133 symmetry classes of measurement planes (`panels.txt`, `actions.txt`).

5. **Unshared six-qubit targets and rank-three planes** (`stage_base.cpp:unshared_mod`, `stage_planes.cpp:local_mod`).
   - `unshared_mod` rules out all six-qubit projected targets without a shared check by enumerating all maximal stabilizer groups compatible with the rank-three opposite-branch test (`three_test`) and confirming zero anchors pass the overlap threshold $32 |\langle v, h \rangle|^2 \ge 5 \|h\|^2 \|v\|^2$.
   - `local_mod` enumerates all 109,375 assignments of local check groups on the four-qubit support for the 13 plane classes involving only rank-three targets. Every valid assignment has four shared checks each carried by three terms, forcing an intersection-dimension contradiction on the remaining five qubits.

6. **Weighted quartet catalogs** (`stage_four.cpp:run_cache`).
   - Rebuilds all 52 complete weighted four-term decomposition catalogs (`catalog/<p>_<q>.bin`), verifying exact amplitude equality `sum == 16 * v` and stabilizer-ray membership for every quartet.

7. **Plane consistency and six-term lift exclusions** (`stage_planes.cpp:six_mod`).
   - Across all 133 non-rank-three plane classes, matches pairs/triples of weighted quartets in simultaneous physical eigenspaces and enumerates all 110,166 candidate six-term sums.
   - `LiftTest::classify` (`extension.hpp`) excludes every one of the 110,166 sums across three exact stages (stage 0: 1,934 forbidden shared-check triples; stage 1: 97,620 failed shared-check lifts; stage 2: 10,612 eliminated after removing first types with no valid extension), leaving 0 survivors (`hist[3] == 0`).

Since every branch of an eight-term expansion leads to a contradiction, $\chi(\mathrm{cat}_{10}) \ge 9$.

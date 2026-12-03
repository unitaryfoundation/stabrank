# Two-copy diagonal shared Pauli

This component verifies the following implication for \(v=(1,1,1,i)/2\). In an eight-term expansion of \(v^{\otimes4}\) in arbitrary pure eight-qubit stabilizer states with complex coefficients, two terms cannot share a signed pure \(Z\) Pauli whose support meets exactly two CS copies. The main proof supplies the lower bound for three CS copies, rank at least six after any single Pauli measurement of four CS copies, and the constraint that any shared signed Pauli in an eight-term expansion must be pure \(Z\). The other copy-support sizes have separate components.

One representative measurement suffices by the physical target symmetry. Its opposite sector is Clifford equivalent to \(CCZ\otimes CS^{\otimes2}\) on seven qubits. It must have exactly six independent surviving terms. The proof covers all \(81,284,860,800\) pure seven-qubit stabilizer rays with 319,253 weighted representatives. Four proved single-ray exclusions leave 28,531 representatives. A largest-support and target-overlap ordering gives 94 possible first terms and 2,549 orbits for the second term. For 2,520 cells, the exact search gives 930 six-term hits. Each represents the target over the Gaussian rationals and every hit fails a necessary binary lift-character system for all seven possible physical diagonal orientations. Of the remaining 29 cells, 18 fail those equations on the first pair, nine close after stronger certified exclusions and two need a third fixed term. Their 48 third-term cells give 4,302 possible four-term sets, zero compatible fifth terms and zero representations after allowing two arbitrary computational basis terms.

## Detached execution

Copy this directory to any empty location. The verification uses local Python, NumPy, SymPy and a C++17 compiler. The tested interpreter is CPython 3.12. The binary format uses little-endian integers. Python and C++ assertions must be enabled. No network service or installation is invoked. The process reads the files next to this README and writes its checked tree, newly compiled programs and outputs under the directory specified by `--work`. Paths containing spaces are supported.

~~~sh
python3 verify.py --mode quick --work /tmp/dd-quick
python3 verify.py --mode rank-sample --work /tmp/dd-rank-sample
python3 verify.py --mode full --work /tmp/dd-full
python3 replay_cs2.py --work /tmp/dd-two-copy
~~~

The full mode reconstructs the proof from projected target amplitudes, the documented finite probes and their symmetry groups. It also regenerates the full ray covering, the full signed-code tables, the candidate dictionaries and the terminal checks. The default compiler is the executable named by the environment variable `CXX`, or `c++` when unset. An explicit `--compiler clang++` is supported. Use separate work directories for concurrently running commands. Repeating a mode in a prior work directory validates the archive and can reuse its completed search shards. Use a fresh work directory for a fresh reproduction. A complete run justifies all three local singleton sources and the 186 rank-five cells used in the search. It treats the three external theorems in the opening paragraph as inputs.

| Mode | Computation |
|---|---|
| `quick` | Recreate all 930 Gaussian identities, test their seven sets of 42 binary lifting variables, reconstruct the 4,302 terminal quadruples by seven successive Pauli projectors, find and independently recheck 12,906 disjoint row contradictions over \(\mathbf F_{524309}\), and recalculate 12 directly witnessed rank-four and 12 rank-three descendants. |
| `rank-sample` | Rebuild one five-qubit rank-five proof for each of the three proof methods, including the entire 2,423,520-ray universe when used, and verify 24 deterministically spaced lower-dimensional probes. |
| `rank-all` | Rebuild all 186 rank-five proofs, including their lower-dimensional exclusions, the 14 ray-cover certificates, seven four-clique certificates and 165 ordered-degree certificates. Verify every additional rank-four or rank-three key needed in the frozen search tables. |
| `single` | Recompute the local stabilizer-state enumeration and intrinsic rank witnesses, the \(\gamma\otimes\theta\otimes CS\) seed and its additional control, and the \((2,1)\otimes CS^{\otimes2}\) seed by independent five-qubit affine enumeration. The mathematical implication to four single-exclusion classes is given in the attached proof. |
| `cover` | Generate all 120 support-direction classes from the full binary subspace lattice and their quadratic polar orbits, reconstruct all 319,253 representatives and their multiplicities, and apply the 780 single-ray bans. |
| `tables` | Rebuild five labeled conflict matrices, each by scanning all 89,451,180 two-check sectors. Check their orbit cardinalities, matrix hashes and the pairs, triples and quadruples of the known positive controls. |
| `search` | Starting from the recovered pair, triple and quadruple tables, enumerate the admissible partner rays for all 28,531 initial representatives, regenerate the 94 and 2,549 first- and second-term cells, and recheck all finite clique/span leaves and group reductions through the 48 final cells. |
| `terminal` | Starting from the 25,863 third candidates for each of the final two fixed pairs, recertify the 24 third-term orbits in each pair, reconstruct the killed-plane tests by direct counting and solve over \(\mathbf F_{65521}\). Both initial pools, their generators and the three conflict tables are included or regenerated. The tests omit fourth-term lift characters. |
| `full` | Run all finite-rank seeds, all five-qubit rank certificates, both complete enumeration stages and both terminal verifiers. |

The five expanded conflict matrices occupy 640 MiB. Additional space is needed for the unpacked archive, recomputed descendant tables, candidate rays, build products and checkpoints. A multi-core machine can run independent modes in separate work directories. The search and rank modes use more time than the small checks. The process prints the number of completed orbits and keeps the per-stage receipt in `WORK/replay/receipt.json`.

The rank-five stage saves one completion receipt for every orbit. A rerun in the same work directory resumes from receipts matching the archive, verifier and input record. To divide the 186 checks across three separate working directories, run `--mode rank-all --rank-shard 0 3`, `--mode rank-all --rank-shard 1 3` and `--mode rank-all --rank-shard 2 3`, each with its own `--work`. The three shards are disjoint and cover the catalog. An unsharded full reproduction uses the first command block above.

After the three shard runs finish, `python3 combine_rank_shards.py /tmp/dd-s0 /tmp/dd-s1 /tmp/dd-s2 --out all-rank-five.json` checks the three complete receipts, rejects missing or repeated cells and binds every recomputed rank-five certificate to its exact source orbit.

The last Python entry point in the first code block recomputes the auxiliary classification of all three-term supports for two CS copies directly from the 36,720 four-qubit stabilizer rays. It checks that the 16 shortest supports have 48 distinct product-ray participants and reproduces all nontiming fields of the earlier two-copy census. Separate work directories retain the full and the auxiliary receipts.

## Certificate structure

The SHA-256 of `inputs.zip` is `f81c5b215300d74e3c6ef4c947460bbc1a629b1fbdaf1e1b267a11db858592f2`. The archive is 60,871,175 bytes and has 3,265 individually named and hashed members. `MANIFEST.json` gives their paths, byte lengths and hashes. `collect_inputs.py` rebuilds the archive if invoked in the source research tree. The distributed numerical verification reads the packaged archive directly.

After extraction, the manuscript for this branch is `research/problems/cs4-eight/out/shared-diagonal-global.md`. The mathematical proof of the local rank inputs is `shared-diagonal-small-targets.md` in the same directory. The ambient pure-\(Z\) incidence theorem and the three-copy lower bound belong to the overall paper. The entry `research/problems/cs4-eight/frozen-rank-five.json` maps each of the 186 promoted rank-five cells to its individual witness. The two pair tables use 137 and 186 such cells. The two triple tables use 869 and 908 lower-bound cells. The final quadruple table uses 1,163. Quantities labeled “ceiling” in the explanatory manuscript are exploratory comparisons and never enter the executable proof.

The fixed-pair and fixed-triple data keep the exact generator lists, the postselection type and the candidate exceptions. The expected phase-vector identity is

\[
T(x)=i^{\,2c_1c_2c_3+a_1a_2+b_1b_2}.
\]

The primary finite-field solver uses \(p=65537,\ i\mapsto256\). Independent checks use \(65521,\ i\mapsto24297\), and \(524309,\ i\mapsto76250\). In a candidate set of at most six stabilizer columns written with entries in \(\{0,\pm1,\pm i\}\), Hadamard's inequality bounds the norm of a full-column-rank minor by \(6^6=46,656\). Thus the Gaussian reduction preserves such a column rank for these three primes. The least-squares calculation used to recover the 930 small-coefficient vectors is followed by a whole-vector Gaussian integer identity with common denominator two. The terminal method stores three mutually disjoint inconsistent coordinate sets for each quadruple, each with at most five coordinates. Two extra basis vectors cannot correct three disjoint contradictions.

## Recorded detached reproduction

On 2026-12-02, the distribution was copied outside the research tree and its proof stages were run in separate initially empty work directories. The environment used CPython 3.12.13, NumPy 2.5.5, SymPy 1.14.0 and Apple Clang 21.0.0 on arm64. The quick exact checks took 7.983 seconds, the complete cover 15.668 seconds, local sources 64.624 seconds, the complete branch search 234.563 seconds and the independent terminal calculation 26.458 seconds. Three concurrent rank shards each took 323–333 seconds. Together they recomputed all 186 distinct rank-five sources and the 722 additional rank-four and 255 additional rank-three descendants. Running the separate two-CS census reproduced all 16 three-term supports. The standalone reports identify the precise checks and individual orbit receipts. [Clean-directory stage receipts](CLEAN-REPLAY.json) · [All 186 rank-five bindings](RANK-FIVE-REPLAY.json)

## Source and data map

Within the unpacked problem directory, the following pairs identify each calculation. Captured five-qubit matrices and terminal candidates allow inspection of individual cases. The unsharded full command regenerates their mathematical content from the appropriate lower-dimensional data.

| Computational claim | Reproduction source and evidence |
|---|---|
| Weighted ray cover | `code/shared_diagonal_ray_orbits.py`, `code/shared_diagonal_ray_cover.py`, `out/shared-diagonal-ray-cover.npz`. The 120 raw polar-orbit blocks are in `scratch/cs4-reading/lift-ray-orbits/` under the extracted root. |
| 1,206 target-symmetry classes of signed two-check codes | `code/shared_diagonal_conflict_orbits.py`, `out/shared-diagonal-conflict-orbits.json`. The verifier recomputes the canonical class of every physical representative; the C++ expander counts all 89,451,180 sectors by class. |
| Rank-five source by eliminating all single-ray choices | `code/shared_diagonal_conflict_probes.py` and `code/shared_diagonal_rank_four_cover.cpp`. Each of the 14 lists of accepted three-qubit probes is reapplied to the actual five-qubit target and rechecked over \(65,537\); the five-qubit covering test then runs on the reconstructed mask. |
| Rank-five source by checking four-cliques | `code/shared_diagonal_conflict_cliques.py`, `code/shared_diagonal_four_cliques.cpp`. All 347,820 five-to-three check sectors are generated and their two-ray tests run again. Additional three-ray exclusions generate the single-ray mask. All seven frozen matrices and their final checksums are compared. |
| Rank-five source by ruling out three ordered neighbors | `code/shared_diagonal_conflict_mass.py`, `out/review-projection-direct-independent.cpp`. For each of 165 cells the verifier recreates the sample ordering, projections, rank-two exclusions, matrix and complete five-qubit degree test. A pilot subsample is insufficient for this conclusion. |
| Rank-four and rank-three sources for the triple and quadruple constraints | `code/shared_diagonal_triple_probes.py`, `out/shared-diagonal-triple-probes.json`, `out/shared-diagonal-quadruple-probes.json`. All additional witness indices are rerun on their physical projected targets in `rank-all`. |
| First and second term enumeration | `code/shared_diagonal_nondiagonal.cpp`, `code/shared_diagonal_maximal_profile.py`, `code/shared_diagonal_second_orbits.py`. The archived ordered first and second pools are `out/shared-diagonal-two-anchors-v2.json` and `scratch/cs4-reading/lift-graphs/v2-second-rays.jsonl`. |
| Primary exact six-term search and physical lift | `code/shared_diagonal_fixed_two_solve.py`, `code/shared_diagonal_sparse_cliques.cpp`, `code/shared_diagonal_physical_characters.py`, `code/shared_diagonal_physical_frontier.py`, `code/shared_diagonal_fixed_three.py`. The 2,549 first-pass cell receipts are in `scratch/cs4-reading/lift-fixed-two-v2/`. |
| Alternate terminal and direct validation of all modular hits | `out/review-projection-dd-known.py`, `out/review-projection-dd-terminal.py`, `out/review-projection-dd-terminal.cpp`, `code/shared_diagonal_terminal_witnesses.py`. These source files use distinct reconstruction and contradiction checks on the exact state vectors. |

# Replaying the first two columns and the joint Pauli tests

For $t=(1,1,1,i)^T$ and $\psi=t^{\otimes3}/8$, this stage covers every ordered first/second pair of a hypothetical exact five-term representation. It supplies joint Pauli exclusions for every representative except row 5735. The complete certificate continues with the exceptional pair. [English paper](https://github.com/xiaoxiaoy0819/cs-stabilizer-rank/releases/download/cs3-v1/CS3-stabilizer-rank.pdf)

## Reproduce the prefix

With Python, NumPy, SymPy and a C++17 compiler, run from `research/cs_cube_lower_six/`. Use an empty scratch directory for `--work`. The prefix can also be copied to a separate location with the driver's `--stage` option.

~~~sh
python -I -B code/prefix_replay.py --work /path/to/new/scratch-directory
~~~

The output `prefix-replay.json` records SHA-256 hashes of the inputs and compiled-program **sources**, comparisons of regenerated lists, run counts and measured times. The checked-in example is a full prefix run from this revision. Timings and compiler versions can differ between machines. [Replay code](../code/prefix_replay.py) · [Reference report](prefix-replay.json)

| Premise or result | Evidence |
|---|---|
| All 8,190 signed Pauli outcomes, including the 54 rank-three outcomes and the auxiliary-state inheritance proof | [Pairwise proof](pairwise-pauli.md), [Z proof](two-full-terms-audit.md), [X proof](local-pauli-visibility-analytic.md), [branch counts](pauli-branch-four.json), [18 weighted matches](local-pauli-visibility.json) |
| Six-qubit score histogram, 418,472 first candidates and 44 orbits at the initial threshold | [Census](overlap-anchors.json), [orbit file](anchor-orbits.tsv) |
| First threshold raised to 464/4096, leaving 201,896 rays and 32 orbits | [Gram and lattice proof](low-fidelity-gram.md), [4,096 phase patterns](low-fidelity-gram.json) |
| Residual criterion and 376,001 tagged second choices, 273,779 compatible, 13,187 representative pairs | [Second-column proof](full-second-anchors.md), [counts by first](full-second-anchor-counts.tsv), [pair representatives](pair-orbits.tsv) |
| All 16 optimal two-copy triples and their complex weights | [All-pairs enumeration](all_anchors.txt), [weighted deck](double_triples_full.json) |
| Nine joint projections with no three-ray span, 13,186 eliminations and zero-based row 5735 left | [Field lemma and rank tests](pauli-branch-four.md), [physical replay argument](../code/double_pauli/physical_audit.md), [seed data](pair-projection-seeds.json), [per-pair receipts](pair-projection-receipts.tsv) |

The exact arithmetic and the analytic arguments have separate roles. The phase-vector and integer tests establish finite statements about the complete dictionaries and recorded witnesses. The proofs above show why the original complex five-column equation would have to produce one of the tested possibilities. The matcher includes a planted positive case. The rank test includes a known rank-three target and a separately certified rank-four control. The physical replay also tests a wrong eigenvalue sign.

# Four-copy postselections with five logical qubits and stabilizer rank at least six

The three sets of Hermitian Pauli measurements below give physical branches of the original eight-qubit target. Stabilizer rank allows arbitrary complex coefficients. These lower bounds constrain an eight-term expansion of the four-copy target.

## Physical contraction

Encode a signed eight-qubit Hermitian Pauli as (negative << 16) | (x << 8) | z, with \(Y=iXZ\), and take the positive eigenspace of the encoded generator. The computational target is \(i^{N(j)}\), omitting normalization, where \(N(j)\) counts adjacent pairs equal to 11. Apply the three commuting projectors without their common normalization. At each output point \(y\), the result is a sum of eight Gaussian units from the eight generator subsets.

The logical chart selects 32 physical points on an affine plane, in binary affine coordinates. A reversible binary affine circuit followed by three computational-basis postselections realizes the restriction. Thus a lower bound on the logical target is a lower bound on the physical branch. The separate integer path-sum implementation, review-projection-direct-physical-audit.py, recovers all 32 stored amplitudes of each of the three seeds. Its JSON records the full charts and logical amplitudes.

## Finite-field and counting proof

Every three-qubit stabilizer ray has a representative with entries in \(\{0,\pm1,\pm i\}\). For an independent collection of \(r\le3\) such columns, some \(r\)-minor is a nonzero Gaussian integer with squared modulus at most \(r^r\le27\), by Hadamard's inequality. A zero residue under \(\mathbf Z[i]\to\mathbf F_p\) implies \(p\) divides the Gaussian norm. Therefore this minor survives at both \(p=65537,\ i\mapsto256\) and \(p=257,\ i\mapsto16\). If an integral target lies in their complex span, all augmented \((r+1)\)-minors vanish modulo both primes. Absence of a modular three-term span therefore proves complex rank at least four. A modular hit is dropped.

A signed two-check code on a five-qubit logical target has three nontrivial commuting signed checks \(u,v,uv\), with the Hermitian multiplication sign retained. A summand containing any of \(-u,-v,-uv\) as a stabilizer is killed. If the postselection has rank at least four, it cannot kill two summands in a five-term expansion. We forbid all nine ordered pairs of those three signed labels, including the diagonal. Every forbidden pair used has an explicit certified code. Sampling codes changes only the strength of this necessary condition.

The primary implementation enumerates all 75,735 five-dimensional binary stabilizer Lagrangians and 32 sign characters on each. A maximal-fidelity summand has positive fidelity since the target is nonzero. Every other summand has fidelity no greater than this maximum. The complete signed partner search enforces this order and the forbidden-label table. If partners survive, a clique search checks the compatible subsets up to cardinality five. Independent complex columns remain independent modulo 65537 because \(r^r\le5^5<65537\). The computational columns in this last check differ from the canonical integral columns only by a nonzero power of two. The three explicit targets satisfy \(32\|t\|^2\le20480\). This bounds all signed 16-bit fidelity scores, including intermediate Walsh sums.

| Schedule / seed | Physical generators | Certified two-check codes | Positive-fidelity firsts | Firsts with partners | Ordered partner entries | Complete five-ray leaves |
|---|---|---:|---:|---:|---:|---:|
| 219754 / 16 | 22784, 2304, 24576 | 45,258 | 2,395,587 | 0 | 0 | 0 |
| 219754 / 12 | 11356, 30740, 39983 | 38,028 | 2,378,160 | 390 | 674 | 0 |
| 219754 / 9 | 57511, 49855, 110290 | 34,608 | 2,372,694 | 13,233 | 24,928 | 0 |

All three runs skipped zero cases. The recursion tests lower-cardinality spans whenever it inserts a ray. The presence of a rank-four descendant separately rules out a one-ray solution.

## Independent five-qubit representation and the two tables for seed 16

The independent implementation, review-projection-direct-independent.cpp, enumerates the dictionary through quadratic phases on affine supports. In support dimensions 0 through 5 it obtains respectively 32, 1984, 39680, 317440, 1015808, 1048576 rays. For each first ray it derives stabilizer signs from amplitude derivatives and unions the forbidden labels for a partner. It applies three sufficient tests.

1. At most 31 permitted unsigned labels, including the identity, cannot contain a stabilizer of order 32.
2. A six-dimensional binary subspace whose 63 nonzero elements are forbidden with both signs intersects every possible five-dimensional Lagrangian.
3. Increasing-pivot reduced-row enumeration exhausts the signed commuting extensions in the allowed set to dimension five.

With the frozen 45,258-code table, just the first two filters resolve 690 rays. The old review-projection-direct-16-affine-45258.json counted 2,422,830 inconclusive firsts and did not perform the third test. The current --filters-only replay reproduces those counts. With all tests and --stride 4096, the third test completes all 592 sampled firsts; none has a partner. The complete primary replay on the frozen table independently returns zero partners for all 2,395,587 nonorthogonal firsts in review-projection-direct-16-frozen-replay.log.

The 120,752-code table permits a complete independent five-qubit check. The three tests respectively resolve 2,419,758, 3,753, 9 firsts and leave none of the 2,423,520 total firsts, even allowing arbitrary partner fidelity. This implementation currently shares the three-qubit certificates at 65537. A second prime and an independently generated three-qubit dictionary are implemented in review-projection-rank3-alt.cpp. Its inputs come from explicit Clifford gates and syndrome-bit deletion in review-projection-direct-alt.py. The first batch reconfirmed 7,574 of the initial 7,577 primary good codes at \(p=257\). A modular hit does not enter the independent certificate.

| Artifact | SHA-256 |
|---|---|
| review-projection-direct-16-cert-45258.bin | 10ce76efbafd76a80f5db8614e6e554a9b7a46a0b80059c79fecc998137891c1 |
| review-projection-five-prefix-wd219754-16.bin, 120,752 codes | bb30e6ef42f94336ae4b85d9b536307f052684a15feccd14faeaa028d8e047a7 |
| review-projection-direct-16-affine-120752.json | 82a3de37a850ae25aaa87f9885d4546efca8c578a9b3238d786bd90335491190 |
| review-projection-direct-219754-16-orbit.npz | f919306d21d402713757abec4eef8481ff3a1608504d578e0e6dd6be66daa6d5 |

## Reproduction and signed orbit files

Run from the repository root.

~~~sh
O=research/problems/cs4-eight/out
clang++ -O3 -std=c++17 research/problems/cs3-five/code/rank3_slice.cpp -o scratch/cs4-review-rank3
clang++ -O3 -std=c++17 "$O/review-projection-five-prefix.cpp" -o scratch/cs4-review-five-prefix
clang++ -O3 -std=c++17 "$O/review-projection-direct-independent.cpp" -o scratch/cs4-review-direct-independent
clang++ -O3 -std=c++17 "$O/review-projection-rank3-alt.cpp" -o scratch/cs4-review-rank3-alt
.venv/bin/python "$O/review-projection-direct-physical-audit.py" --candidate 16 12 9
scratch/cs4-review-five-prefix "$O/review-projection-direct-16-cert-45258.bin" scratch/cs4-review-frozen.tsv 2500000 0 0 2500000 1
scratch/cs4-review-direct-independent "$O/review-projection-five-prefix-wd219754-16.bin"
.venv/bin/python "$O/review-projection-direct-five.py" --rank-three scratch/cs4-review-rank3 --candidate 16 --batch 0 --batch-size 8000
.venv/bin/python "$O/review-projection-direct-alt.py" --checker scratch/cs4-review-rank3-alt --candidate 16 --batch 0
.venv/bin/python "$O/review-projection-direct-orbit.py" --candidate 16
~~~

Replay disjoint batches 0 through 5 of size 8000 for the frozen table and 0 through 15 for the larger table. The --assemble option uses all matching batches present. Seeds 12 and 9 use batches 0 through 5. The physical orbit generator uses four local target-fixing 24-element affine monomial Clifford groups, copy permutations, and the global antiunitary \(CZ^{\otimes4}K\). Each NPZ file contains a uint64 keys vector. Passing slices of it to decode(keys) in review-projection-direct-orbit.py returns the seven positive signed checks encoded as (unsigned << 1) | negative, where unsigned is (x << 8) | z. Flip the low bit for the original ray signatures killed by the code. Each such projector can kill at most two terms of an eight-term expansion. The three orbit sizes in table order are 497,664, 3,981,312, and 15,925,248.

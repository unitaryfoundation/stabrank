# Three copies of the controlled-S magic state

Yuchen Liu, School of Physics, Peking University, Beijing 100871, China.

The claim is that the tensor cube of $(1,1,1,i)/2$ has complex stabilizer rank at least six. Each summand may be any pure six-qubit stabilizer state. Ruoyu Liu previously ruled out four terms, and the challenge already records an upper bound of six. The new exclusion concerns five terms.

Signed Pauli postselection bounds pairwise overlaps in a hypothetical five-term decomposition. Gram constraints and exact enumeration leave 13,187 ordered anchor pairs up to symmetry. A joint Pauli projection excludes 13,186 of them. For the exceptional pair, contractions and antiunitary symmetry restrict the coefficients to 564 pairs. Further contractions and finite-field span checks exclude every pair. The article *The exact stabilizer rank of three controlled-S magic states* gives the mathematical reductions and explicit six-term upper bound.

In a checkout of the upstream challenge with the files from this contribution at their indicated paths, run these commands with Python 3.11 or later, NumPy, SymPy, jsonschema and a C++17 compiler. Use the ordinary interpreter with assertions enabled.

```sh
python verify_challenge/validate_bounds.py bounds/CS-m3-lower-6.json
python verify_challenge/stabrank_verify.py bounds/CS-m3-lower-6.json
```

The lower witness uses the files in this directory. For a fork PR, the upstream workflow stages new certificate entry scripts alongside trusted helpers. A maintainer can check the complete multi-file contribution in a reviewed checkout. [Upstream contribution rules](https://github.com/unitaryfoundation/stabrank/blob/main/CONTRIBUTING.md#submitting)

Yuchen Liu selected the problem, directed the study and requested independent checks. OpenAI Codex developed the reductions, code and manuscript. The author also obtained model-assisted reviews. This contribution contains the computational certificate and supporting data for the challenge, under the repository's Apache-2.0 license.

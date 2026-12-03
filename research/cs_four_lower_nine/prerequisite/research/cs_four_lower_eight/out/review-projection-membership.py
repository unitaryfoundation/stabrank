"""Seven-term prefix test and independent GL(2,2) closure audit of recovery codes.

Input ray generators use the public interface p=(x<<8)|z|(negative<<16),
P(x,z)=i^popcount(x&z) X^x Z^z. Bits 0 and 1 form the first local block.
Nothing in this program proves a bound from an unsampled pair.
"""

import argparse
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent


class RecoveryCodes:
    def __init__(self, m=4):
        self.m = m
        self.size = 16 ** m
        self.phase_bit = self.size
        self.chunk_mask = (1 << (2 * m)) - 1
        self.n = 2 * m
        self.mask = sum(3 << (4 * j) for j in range(m))
        report = json.loads((HERE / f"review-projection-codes-m{m}.json").read_text())
        self.canon = np.array(report["local_pair_canonicalization"], dtype=np.int16)
        local_pairs = sorted(set(map(tuple, self.canon[:, :2])))
        reverse = {pair: n for n, pair in enumerate(local_pairs)}
        self.canonical_id = np.array([reverse[a, b] for a, b, _, _ in self.canon], dtype=np.int32)
        self.flips = np.array([2 * (sa < 0) + (sb < 0) for _, _, sa, sb in self.canon], dtype=np.int8)
        self.radix = len(local_pairs)
        self.good = np.zeros(self.radix ** m * 4, dtype=np.bool_)
        self.shapes = {}
        for pairs, signs in report["matching_representatives"]:
            for arrangement in set(permutations(tuple(map(tuple, pairs)))):
                ids = tuple(reverse[p] for p in arrangement)
                signed = [2 * (sa < 0) + (sb < 0) for sa, sb in signs]
                key = sum(i * self.radix ** k for k, i in enumerate(ids))
                self.good[4 * key + np.array(signed)] = True
                self.shapes[key] = (ids, signed)
        all_v = np.arange(self.size, dtype=np.int32)
        self.pop = np.array([int(v).bit_count() for v in all_v], dtype=np.int8)
        self.ycount = self.pop[all_v & (all_v >> 2) & self.mask]
        # x,z external -> local Pauli nibbles internal. Signs remain separate.
        x, z = all_v >> self.n, all_v & self.chunk_mask
        self.to_local = np.zeros_like(all_v)
        for i in range(m):
            nibble = (((x >> (2*i)) & 3) << 2) | ((z >> (2*i)) & 3)
            self.to_local |= nibble << (4*i)
        self.from_local = np.argsort(self.to_local).astype(np.int32)
        self.by_local = [np.nonzero(self.canonical_id == k)[0] for k in range(self.radix)]

    def joint_signbit(self, p, q):
        e = (self.ycount[p] + self.ycount[q] - self.ycount[p ^ q] +
             2 * self.pop[p & (q >> 2) & self.mask]) % 4
        return e

    def lookup(self, p, q, signs):
        key = np.zeros(np.broadcast_shapes(np.shape(p), np.shape(q)), dtype=np.int32)
        flips = np.array(signs, dtype=np.int8, copy=True)
        for i in range(self.m):
            local = (((p >> (4*i)) & 15) << 4) | ((q >> (4*i)) & 15)
            key += self.canonical_id[local] * self.radix ** i
            flips = flips ^ self.flips[local]
        return self.good[4 * key + flips]

    def signed_group(self, generators):
        if len(generators) != self.n:
            raise ValueError(f"expected {self.n} generators")
        labels = np.array([0], dtype=np.int32)
        signs = np.array([0], dtype=np.int8)
        for entry in generators:
            if entry < 0 or entry >= 2*self.size:
                raise ValueError("Pauli generator out of bounds")
            p = int(self.to_local[entry % self.size])
            if p in labels:
                raise ValueError("generators are dependent")
            e = self.joint_signbit(labels, p)
            if np.any(e % 2):
                raise ValueError("generators do not commute")
            labels = np.concatenate((labels, labels ^ p))
            signs = np.concatenate((signs, signs ^ (e // 2) ^ int(entry >= self.size)))
        return labels[1:], signs[1:]

    def _external(self, p, negative):
        return int(self.from_local[p]) | (self.phase_bit if negative else 0)

    def exclusion(self, left, right, *, all_hits=False):
        a, sa = left
        b, sb = right
        shared, lidx, ridx = np.intersect1d(a, b, assume_unique=True, return_indices=True)
        same = np.nonzero(sa[lidx] == sb[ridx])[0]
        if len(same):
            i = int(same[0])
            return {"kind": "one", "checks": [self._external(shared[i], 1 - sa[lidx[i]])]}
        # In any seven-term decomposition a pair cannot share two independent
        # unsigned stabilizers: some common nonidentity has the same sign.
        assert len(shared) in (0, 1)
        answers = []
        for i in range(0, len(a), 16):
            aa, ssa = a[i:i+16, None], sa[i:i+16, None]
            # Opposite eigenvalues eliminate the corresponding original rays.
            neg_a, neg_b = 1 - ssa, 1 - sb
            accept = self.lookup(aa, b[None, :], (2 * neg_a) ^ neg_b[None, :])
            for j, k in np.argwhere(accept):
                row = {"kind": "two", "checks": [self._external(int(aa[j, 0]), int(neg_a[j, 0])),
                                                  self._external(int(b[k]), int(neg_b[k]))]}
                if not all_hits:
                    return row
                answers.append(row)
        return answers if all_hits else None

    def forbidden(self, generators):
        """For signed P in a second ray, give the first signed stabilizer it conflicts with.

        Returned array uses the external encoding on both index and values.
        -1 means this P gives no exclusion, -2 means a shared signed stabilizer.
        Otherwise the value is a signed *stabilizer of the anchor*. Negating
        that value and the index gives the two actual recovery code checks.
        """
        left, phases = self.signed_group(generators)
        labels = np.arange(self.size, dtype=np.int32)
        table = np.full(2*self.size, -1, dtype=np.int32)
        output_labels = self.from_local[labels]
        for p, sign in zip(left, phases):
            for second_sign in (0, 1):
                verdict = self.lookup(int(p), labels, 2 * (1 - sign) + (1 - second_sign))
                indices = output_labels[verdict] + second_sign * self.size
                table[indices] = self._external(int(p), int(sign))
        table[self.from_local[left] + self.size * phases.astype(np.int32)] = -2
        assert table[0] == -1 and table[self.size] == -1
        return table

    def signed_group_batch(self, generators):
        """Expand B x n external signed generators to B x (2^n-1) external labels."""
        generators = np.asarray(generators, dtype=np.int32)
        if generators.ndim != 2 or generators.shape[1] != self.n:
            raise ValueError("a batch needs one n-generator row per ray")
        if np.any(generators < 0) or np.any(generators >= 2*self.size):
            raise ValueError("signed generator out of bounds")
        batch = len(generators)
        labels = np.zeros((batch, 1), dtype=np.int32)
        phases = np.zeros((batch, 1), dtype=np.int8)
        for j in range(self.n):
            p = self.to_local[generators[:, j] % self.size, None]
            sign = (generators[:, j, None] >= self.size).astype(np.int8)
            if np.any(labels == p):
                raise ValueError("dependent generators in batch")
            e = self.joint_signbit(labels, p)
            if np.any(e % 2):
                raise ValueError("noncommuting generators in batch")
            labels = np.concatenate((labels, labels ^ p), axis=1)
            phases = np.concatenate((phases, phases ^ sign ^ (e // 2)), axis=1)
        return self.from_local[labels[:, 1:]] + self.size*phases[:, 1:].astype(np.int32)

    def audit(self, physical_path=None):
        # Expand each PHYSICAL ordered generator pair and actual signs; index
        # the joint projector by the two smallest signed Pauli labels. Each
        # code must occur with each of its six ordered changes of generators.
        keys = []
        by_weight = Counter()
        killed_hist = Counter()
        # Explicit product witnesses from CS^2=a A^2 + b B^2 -2 C^2,
        # A=constant, B=(-1)^(xy), C=delta_11, a=(1+i)/2,b=(1-i)/2.
        blocks = ([first,first]+tail for first in "ABC"
                  for tail in ([[]] if self.m==2 else ([[j] for j in "AB"] if self.m==3
                                                         else [[j,j] for j in "ABC"])))
        control_rays = []
        for atoms in blocks:
            gen = []
            for block, atom in enumerate(atoms):
                for j in (2*block,2*block+1):
                    if atom == "C":
                        gen.append(self.size | (1 << j))
                    else:
                        gen.append((1 << (self.n+j)) | ((1 << (j^1)) if atom == "B" else 0))
            labels, phases = self.signed_group(gen)
            dead = np.zeros(2*self.size, dtype=np.bool_)
            dead[2*labels + (1-phases)] = True
            control_rays.append(dead)
        if self.m == 2:
            for a in range(3):
                for b in range(a):
                    # A recovery check can kill at most one of the three
                    # terms in the exact two-copy expansion.
                    assert not np.any(control_rays[a] & control_rays[b])
        physical = 0
        for key, (ids, signs) in self.shapes.items():
            p = np.zeros(1, dtype=np.int32)
            q = np.zeros(1, dtype=np.int32)
            orientation = np.zeros(1, dtype=np.int8)
            for i, local_id in enumerate(ids):
                pairs = self.by_local[local_id]
                p = (p[:, None] | ((pairs >> 4).astype(np.int32) << (4*i))).ravel()
                q = (q[:, None] | ((pairs & 15).astype(np.int32) << (4*i))).ravel()
                orientation = (orientation[:, None] ^ self.flips[pairs]).ravel()
            phase = self.joint_signbit(p, q)
            assert not np.any(phase % 2)
            for signed in signs:
                actual = orientation ^ signed
                assert np.all(self.lookup(p, q, actual))
                u = 2*p + (actual >> 1)
                v = 2*q + (actual & 1)
                w = 2*(p ^ q) + ((actual >> 1) ^ (actual & 1) ^ (phase // 2))
                killed = np.zeros(len(p), dtype=np.int8)
                for dead in control_rays:
                    killed += dead[u] | dead[v] | dead[w]
                for k,n in enumerate(np.bincount(killed, minlength=len(control_rays)+1)):
                    killed_hist[k] += int(n)
                assert np.all(self.lookup(q, p, 2 * (actual & 1) + (actual >> 1)))
                assert np.all(self.lookup(p, p ^ q, 2 * (actual >> 1) + (w & 1)))
                low = np.minimum(np.minimum(u, v), w)
                med = u + v + w - low - np.maximum(np.maximum(u, v), w)
                keys.append((low.astype(np.uint64) << (4*self.m + 1)) | med.astype(np.uint64))
                physical += len(p)
                first, second = int(p[0]), int(q[0])
                block_w = lambda x: sum(bool((x >> (4*i)) & 15) for i in range(self.m))
                weights = tuple(sorted(block_w(x) for x in (first, second, first ^ second)))
                by_weight[weights] += len(p)
        unique, multiplicity = np.unique(np.concatenate(keys), return_counts=True)
        assert np.all(multiplicity == 6)
        assert all(n % 6 == 0 for n in by_weight.values())
        assert max(k for k,n in killed_hist.items() if n) <= len(control_rays) - {2:2,3:3,4:6}[self.m]
        if physical_path is not None:
            u = (unique >> (4*self.m+1)).astype(np.int32)
            v = (unique & (2*self.size-1)).astype(np.int32)
            p, q = u >> 1, v >> 1
            w = 2 * (p ^ q) + ((u & 1) ^ (v & 1) ^ (self.joint_signbit(p, q) // 2))
            # The three opposite-signed Paulis of a projector are exactly
            # the possible signed stabilizers of an annihilated pure ray.
            killing = np.column_stack([self.from_local[j >> 1] + self.size*(1-(j & 1))
                                       for j in (u,v,w)]).astype(np.int32)
            np.savez_compressed(physical_path, killing=killing)
        return {"m": self.m, "physical_ordered_checks": physical, "distinct_signed_codes": len(unique),
                "required_multiplicity": 6, "min_multiplicity": int(multiplicity.min()),
                "max_multiplicity": int(multiplicity.max()),
                "by_nonidentity_block_weight": {str(w): n // 6 for w, n in sorted(by_weight.items())},
                "known_product_witness_counts_by_number_of_terms_killed":
                    {k:n//6 for k,n in sorted(killed_hist.items()) if n}}

    def dense_replay(self, binary):
        if self.m != 4:
            raise ValueError("the dense replay uses eight-qubit wavefunctions")
        reps = sorted(set(map(tuple, self.canon[:, :2])))
        lines = []
        for pairs in combinations_with_replacement(reps, self.m):
            p = sum(int(a) << (4*i) for i, (a, _) in enumerate(pairs))
            q = sum(int(b) << (4*i) for i, (_, b) in enumerate(pairs))
            if not p or not q or p == q or self.joint_signbit(p, q) % 2:
                continue
            x,z = divmod(int(self.from_local[p]),256)
            u,v = divmod(int(self.from_local[q]),256)
            for s,t in product((1,-1), repeat=2):
                truth = bool(self.lookup(p, q, 2*(s<0)+(t<0)))
                lines.append(f"{x} {z} {s} {u} {v} {t} {int(truth)}\n")
        proc = subprocess.run([str(binary)], input="".join(lines), text=True, capture_output=True, check=True)
        return json.loads(proc.stdout)

    def random_ray(self, rng):
        # Draw uniformly from ordered independent Lagrangian bases, then draw
        # a uniform sign character. For a fixed already chosen span all
        # allowable new directions have the same rejection probability.
        generators, span = [], {0}
        while len(generators) < self.n:
            p = int(rng.integers(1, self.size))
            if p in span or any((((a >> self.n) & p) ^ ((p >> self.n) & a)) .bit_count() % 2
                                for a in generators):
                continue
            generators.append(p)
            span.update([q ^ p for q in span])
        return [p | (int(rng.integers(2)) * self.size) for p in generators]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--copies", type=int, default=4, choices=(2, 3, 4))
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--dense-replay", type=Path)
    ap.add_argument("--physical", action="store_true", help="also save three conflicting signed Paulis per code")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=719658)
    args = ap.parse_args()
    codes = RecoveryCodes(args.copies)
    start = time.monotonic()
    if args.audit:
        receipt = codes.audit(HERE / f"review-projection-physical-m{args.copies}.npz" if args.physical else None)
        receipt["seconds"] = time.monotonic() - start
        (HERE / f"review-projection-membership-audit-m{args.copies}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
    if args.dense_replay:
        receipt = codes.dense_replay(args.dense_replay)
        receipt["seconds_including_any_audit"] = time.monotonic() - start
        (HERE / "review-projection-dense.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
    if args.pilot:
        rng = np.random.default_rng(args.seed)
        histogram = Counter()
        failures = []
        for i in range(args.pilot):
            g = codes.random_ray(rng)
            h = codes.random_ray(rng)
            proof = codes.exclusion(codes.signed_group(g), codes.signed_group(h))
            histogram[proof["kind"] if proof else "uncovered"] += 1
            if not proof and len(failures) < 8:
                failures.append([g, h])
        receipt = {"m": args.copies, "pairs": args.pilot, "seed": args.seed, "histogram": dict(histogram),
                   "uncovered_examples": failures, "seconds_including_any_audit": time.monotonic()-start}
        (HERE / f"review-projection-pair-pilot-m{args.copies}-{args.seed}-{args.pilot}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))

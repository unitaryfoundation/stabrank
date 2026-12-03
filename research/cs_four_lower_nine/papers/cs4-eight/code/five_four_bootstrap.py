"""Exclude four arbitrary stabilizers for all three positive transverse CS-cube branches."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
OUT = TOPIC/"out"
WORK = TOPIC.parents[2]/"scratch/cs4-calibration"


def main():
    result = []
    for weight in (1,2,3):
        path = OUT/f"review-projection-five-codes-w{weight}.npz"
        with np.load(path, allow_pickle=False) as data:
            measured = data["codes"]
            kill = np.unique(measured ^ 1)
        flags = np.zeros(2048,dtype=np.uint8)
        flags[(kill >> 1) | ((kill & 1) << 10)] = 1
        ban = WORK/f"five-four-ban-{weight}.bin"
        ban.write_bytes(flags.tobytes())
        hist = []
        for k in range(6):
            file = WORK/f"five-four-w{weight}-k{k}.jsonl"
            subprocess.run([WORK/"logical_dictionary","5",str(k),ban,file,"0","-1"],
                           check=True,capture_output=True)
            hist.append(sum(json.loads(v)["hits"] for v in file.read_text().splitlines()))
        record = json.loads((OUT/f"review-projection-five-codes-w{weight}.json").read_text())
        support_size = sum(bool(x or y) for x,y in record["five_qubit_amplitudes"])
        if any(hist[1:]) or (hist[0] and support_size <= 4):
            raise ValueError("remaining dictionary did not exclude four terms")
        result.append({"weight":weight,"rank_at_least_four_projection_count":len(measured),
                       "input_code_sha256":sha256(path.read_bytes()).hexdigest(),
                       "nonzero_target_coordinates":support_size,
                       "rays_surviving_by_affine_support_dimension":hist})
    (OUT/"five-four-seed-residual-rays.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()

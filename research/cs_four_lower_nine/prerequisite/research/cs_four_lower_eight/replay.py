"""Rebuild the seven-column exclusion and the required CS-cube certificate.

The accompanying anchor and recovery proofs give the analytic implications
from the finite tests below. All generated data are fresh in a private
temporary directory. NumPy and a C++17 compiler are needed.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ANCHORS = ("anchor_census.py", "anchor_controls.py", "anchor_orbits.py",
           "anchor_orbits.cpp", "anchor_replay.py", "review_projection.py")
RECOVERY = ("review-projection-codes.py", "review-projection-membership.py",
            "review-projection-prefix.py", "review-projection-dense.cpp")


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rebuild(source, work):
    problem = work / "research" / "problems" / "cs4-eight"
    code, out = problem / "code", problem / "out"
    for folder in (code, out, problem/"data", work/"scratch"):
        folder.mkdir(parents=True)
    for names, folder in ((ANCHORS, code), (RECOVERY, out)):
        for name in names:
            shutil.copyfile(source / folder.name / name, folder / name)
    py = sys.executable
    run(py, code/"anchor_replay.py")
    run(py, code/"review_projection.py")
    for m in (2, 3, 4):
        run(py, out/"review-projection-codes.py", "--copies", m)
        run(py, out/"review-projection-membership.py", "--copies", m, "--audit")
    dense = work / "dense"
    run("c++", "-std=c++17", "-O3", out/"review-projection-dense.cpp", "-o", dense)
    run(py, out/"review-projection-membership.py", "--copies", 4, "--dense-replay", dense)
    run(py, out/"review-projection-prefix.py", "--relaxed")
    prefix = read(out/"review-projection-seven-relaxed.json")
    require(prefix["tested_ordered_physical_pairs"] == 30191616, "physical pair enumeration")
    require(prefix["surviving_pairs"] == 6, "retained pairs")
    dimensions = [b["allowed_unsigned_binary_span_dimension"]
                  for a in prefix["records"] for b in a["partners"]]
    require(sorted(dimensions) == [8, 8, 8, 10, 10, 10], "six residual ranks")
    require(all(16-k >= 2 for k in dimensions), "a pair of residual rays can share a signed stabilizer")
    require(read(out/"review-projection-dense.json")["disagreements"] == 0, "dense recovery control")
    return prefix


if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("The certificate requires Python assertions.")
    here = Path(__file__).resolve().parent
    entry = (here / "cert_cs_cube_lower_six.py")
    source = here.parent / "research" / "cs_four_lower_eight"
    if len(sys.argv) == 3 and sys.argv[1] == "--development-root":
        source = Path(sys.argv[2]).resolve()
        entry = here / "cert_cs_cube_lower_six.py"
    elif len(sys.argv) != 1:
        sys.exit("usage: cert_cs_four_lower_eight.py [--development-root <folder>]")
    cube = subprocess.run([sys.executable, str(entry)], check=True, stdout=subprocess.PIPE, text=True)
    require("CERTIFIED chi(CS^3) >= 6" in cube.stdout.splitlines(), "cube prerequisite")
    with tempfile.TemporaryDirectory(prefix="cs4-eight-") as folder:
        rebuild(source, Path(folder))
    print("CERTIFIED chi(CS^4) >= 8")

"""Replay the pinned public CS-cube proof and the four-copy exclusion offline."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("Assertions are required.")
    src = Path(__file__).resolve().parents[1] / "research" / "cs_four_lower_eight"
    archive = src / "cube-replay.zip"
    if sha256(archive.read_bytes()).hexdigest() != "847fdc2b33a46c6f95c1d87471095b35d25bf8b90d32de539cba0973434a4766":
        sys.exit("Unexpected cube prerequisite archive")
    with tempfile.TemporaryDirectory(prefix="cs-cube-input-") as td:
        root = Path(td).resolve()
        with ZipFile(archive) as z:
            for item in z.infolist():
                dst = (root / item.filename).resolve()
                if not dst.is_relative_to(root):
                    sys.exit("Invalid cube archive member")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(item))
        replay = root / "verify_challenge" / "replay_four.py"
        shutil.copyfile(src / "replay.py", replay)
        subprocess.run([sys.executable, replay, "--development-root", src], check=True)

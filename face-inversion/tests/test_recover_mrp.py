"""CPU unit tests for MRP pseudo-inverse embedding recovery."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as _pd  # noqa: F401 - required by recover_mrp.py
except ImportError:  # pragma: no cover
    np = None

FACE_DIR = Path(__file__).resolve().parents[1]
RECOVER_SCRIPT = FACE_DIR / "recover_mrp.py"


@unittest.skipIf(np is None, "numpy and pandas are required to run MRP recovery tests")
class RecoverMrpTests(unittest.TestCase):
    def test_pseudoinverse_recovery_shape_projection_and_similarity(self) -> None:
        rng = np.random.default_rng(42)
        n, m = 128, 512
        x_true = rng.normal(size=(m, 1))
        x_true /= np.linalg.norm(x_true)
        proj = rng.normal(size=(n, m))
        y = (1.0 / np.sqrt(n)) * (proj @ x_true)
        packed = np.concatenate([y.flatten(), proj.flatten()])

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            for split in ("train", "test"):
                emb_dir = data_dir / "mrp" / split / "embeddings"
                img_dir = data_dir / "mrp" / split / "images"
                emb_dir.mkdir(parents=True, exist_ok=True)
                img_dir.mkdir(parents=True, exist_ok=True)
                np.save(emb_dir / "sample.npy", packed)

            proc = subprocess.run(
                [sys.executable, str(RECOVER_SCRIPT), "--data_dir", str(data_dir), "--device", "cpu"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            recovered = np.load(data_dir / "mrp_recovered" / "test" / "embeddings" / "sample.npy")
            self.assertEqual(recovered.shape, (m, 1, 1))

            x_rec = recovered.reshape(m, 1)
            reprojected = (1.0 / np.sqrt(n)) * (proj @ x_rec)
            self.assertLess(np.max(np.abs(reprojected - y)), 1e-5)

            cos_sim = float((x_rec.T @ x_true).item() / (np.linalg.norm(x_rec) * np.linalg.norm(x_true)))
            self.assertGreater(cos_sim, 0.3)


if __name__ == "__main__":
    unittest.main()

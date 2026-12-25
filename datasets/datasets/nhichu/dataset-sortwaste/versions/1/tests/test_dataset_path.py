import tempfile
import unittest
from pathlib import Path

import yaml

from albench.al.dataset import pool_images, write_round_data_yaml


class DatasetPathTests(unittest.TestCase):
    def test_relative_path_is_resolved_from_yaml_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export = root / "export_sortwaste"
            image = export / "train" / "images" / "sample.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"png")
            data_yaml = export / "data.yaml"
            data_yaml.write_text(yaml.safe_dump({
                "path": ".",
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "nc": 1,
                "names": ["PET"],
            }), encoding="utf-8")
            cwd = Path.cwd()
            try:
                # Reproduce Colab: current directory is not the dataset folder.
                import os
                os.chdir(root.parent)
                self.assertEqual(pool_images(str(data_yaml)),
                                 [str(image.resolve())])
                out = export / "round.yaml"
                write_round_data_yaml(str(data_yaml), str(export / "train.txt"),
                                      str(out))
                written = yaml.safe_load(out.read_text(encoding="utf-8"))
                self.assertTrue(Path(written["val"]).is_absolute())
                self.assertEqual(Path(written["val"]),
                                 Path(written["val"]).resolve())
                self.assertEqual(Path(written["val"]),
                                 (export / "val/images").resolve())
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()

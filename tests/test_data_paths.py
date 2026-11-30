"""Offline checks for original-manifest compatibility on Windows."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from src.data_paths import portable_filename, resolve_image_path
from src.download_plantdoc import extract_tomato_images
from src.train import ManifestDataset, get_transform


class DataPathTests(unittest.TestCase):
    def test_original_manifest_can_load_portable_image_without_modification(self):
        original = "plantdoc/train/Tomato leaf/example.jpg?123.jpg"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "plantdoc/train/Tomato leaf/example.jpg%3F123.jpg"
            target.parent.mkdir(parents=True)
            Image.new("RGB", (256, 256), "green").save(target)
            frame = pd.DataFrame({"path": [original], "label_idx": [7]})
            dataset = ManifestDataset(frame, root, get_transform("none", train=False))
            tensor, label = dataset[0]
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertEqual(label, 7)
            self.assertEqual(frame.at[0, "path"], original)
            self.assertEqual(resolve_image_path(root, original), target)

    def test_safe_names_are_unchanged(self):
        self.assertEqual(portable_filename("leaf%20image.jpg"), "leaf%20image.jpg")
        self.assertEqual(resolve_image_path(Path("data/raw"), "plantvillage/leaf.jpg"),
                         Path("data/raw/plantvillage/leaf.jpg"))

    def test_archive_extracts_only_tomato_and_is_safe_to_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, destination = root / "source.zip", root / "images"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("PlantDoc/train/Tomato leaf/a?x.jpg", b"tomato train")
                zipped.writestr("PlantDoc/test/Tomato leaf/b.JPG", b"tomato test")
                zipped.writestr("PlantDoc/test/Bell_pepper leaf/bad?name.jpg", b"pepper")
                zipped.writestr("PlantDoc/README.md", b"readme")
            self.assertEqual(extract_tomato_images(archive, destination), 2)
            self.assertEqual(extract_tomato_images(archive, destination), 2)
            self.assertEqual((destination / "train/Tomato leaf/a%3Fx.jpg").read_bytes(), b"tomato train")
            self.assertFalse((destination / "test/Bell_pepper leaf").exists())
            (destination / "test/Tomato leaf/b.JPG").write_bytes(b"different data")
            with self.assertRaisesRegex(ValueError, "not overwriting"):
                extract_tomato_images(archive, destination)

    def test_archive_rejects_portable_filename_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "source.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("PlantDoc/train/Tomato leaf/a?x.jpg", b"one")
                zipped.writestr("PlantDoc/train/Tomato leaf/a%3Fx.jpg", b"two")
            with self.assertRaisesRegex(ValueError, "collision"):
                extract_tomato_images(archive, root / "images")


if __name__ == "__main__":
    unittest.main()

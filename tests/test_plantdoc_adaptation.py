"""Checks for held-out PlantDoc adaptation and legacy evaluation compatibility."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src import train
from src.prepare import LABELS
from src.prepare_plantdoc import build_plantdoc_manifest, validate_plantdoc_splits
from src.resnet18 import build_resnet18


def original_manifest() -> pd.DataFrame:
    rows = []
    for label_idx, label in enumerate(LABELS):
        for orig_split, count in [("train", 5), ("test", 1)]:
            for image in range(count):
                path = f"plantdoc/{orig_split}/{label}/{image}.png"
                rows.append({"path": path, "source": "plantdoc", "label": label,
                             "label_idx": label_idx, "orig_split": orig_split,
                             "group_id": path, "phash": f"{len(rows):016x}",
                             "is_duplicate": False, "split": "field_test", "width": 256, "height": 256})
    for split in ["train", "val", "test"]:
        for label_idx, label in enumerate(LABELS):
            path = f"plantvillage/{split}/{label}.png"
            rows.append({"path": path, "source": "plantvillage", "label": label,
                         "label_idx": label_idx, "orig_split": "", "group_id": path,
                         "phash": f"{len(rows):016x}", "is_duplicate": False,
                         "split": split, "width": 256, "height": 256})
    excluded = rows[0].copy()
    excluded.update(path="plantdoc/excluded.png", group_id="excluded", is_duplicate=True, split="excluded")
    rows.append(excluded)
    return pd.DataFrame(rows)


def pd_config(**overrides) -> dict:
    return {**train.DEFAULT_CONFIG, "experiment": "PD1", "model": "resnet18", "train_source": "plantdoc",
            "eval_sets": ["plantdoc_official_test"], "cap": None, "pretrained": False,
            "epochs": 1, "warmup_epochs": 0, "lr": 0.0001, "backbone_lr": 0.00001,
            "batch_size": 8, "num_workers": 0, "n_bootstrap": 10, **overrides}


class PlantDocAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_split_is_reproducible_order_independent_and_preserves_metadata(self):
        original = original_manifest()
        snapshot = original.copy(deep=True)
        derived = build_plantdoc_manifest(original)
        pd.testing.assert_frame_equal(original, snapshot)
        again = build_plantdoc_manifest(original.sample(frac=1, random_state=3))
        self.assertEqual(derived.set_index("path")["split"].to_dict(),
                         again.set_index("path")["split"].to_dict())
        pd.testing.assert_frame_equal(original.drop(columns="split"), derived.drop(columns="split"))
        untouched = original["source"].eq("plantvillage") | original["is_duplicate"]
        pd.testing.assert_frame_equal(original[untouched], derived[untouched])
        for split, expected in [("train", 32), ("val", 8), ("plantdoc_official_test", 8)]:
            self.assertEqual(len(train.get_split(derived, split, "plantdoc")), expected)
        pd.testing.assert_frame_equal(train.get_split(original, "plantdoc_official_test").drop(columns="split"),
                                      train.get_split(derived, "plantdoc_official_test").drop(columns="split"))

    def test_leakage_class_mapping_and_exclusion_are_rejected(self):
        derived = build_plantdoc_manifest(original_manifest())
        train_idx = derived.index[derived.source.eq("plantdoc") & derived.split.eq("train")][0]
        val_idx = derived.index[derived.source.eq("plantdoc") & derived.split.eq("val")][0]
        official_idx = derived.index[derived.source.eq("plantdoc") & derived.orig_split.eq("test")][0]
        for key in ["path", "group_id", "phash"]:
            with self.subTest(key=key):
                bad = derived.copy()
                bad.at[train_idx, key] = bad.at[val_idx, key]
                with self.assertRaisesRegex(ValueError, "overlap|duplicate"):
                    validate_plantdoc_splits(bad)
        bad = derived.copy()
        bad.at[official_idx, "split"] = "train"
        with self.assertRaisesRegex(ValueError, "official PlantDoc test"):
            validate_plantdoc_splits(bad)
        bad = derived.copy()
        bad.loc[bad.is_duplicate, "split"] = "train"
        with self.assertRaisesRegex(ValueError, "Excluded"):
            validate_plantdoc_splits(bad)
        bad = derived.copy()
        bad.at[train_idx, "label_idx"] = (int(bad.at[train_idx, "label_idx"]) + 1) % 8
        with self.assertRaisesRegex(ValueError, "class order"):
            validate_plantdoc_splits(bad)
        bad = derived.drop(index=official_idx)
        with self.assertRaisesRegex(ValueError, "all 8 classes"):
            validate_plantdoc_splits(bad)

    def test_unsafe_evaluation_and_original_manifest_training_are_rejected(self):
        original = original_manifest()
        derived = build_plantdoc_manifest(original)
        for eval_sets in [None, [], ["plantdoc_field"], ["plantdoc_field", "plantdoc_official_test"]]:
            with self.subTest(eval_sets=eval_sets), self.assertRaises(ValueError):
                train.validate_run_data(derived, pd_config(eval_sets=eval_sets))
        with self.assertRaisesRegex(ValueError, "derived train/val/test"):
            train.validate_run_data(original, pd_config())
        with self.assertRaisesRegex(ValueError, "cap: null"):
            train.validate_run_data(derived, pd_config(cap=250))
        train.validate_run_data(original, dict(train.DEFAULT_CONFIG))
        self.assertEqual(train.get_eval_sets({}), train.EVAL_SETS)

    def test_full_initial_checkpoint_and_head_are_loaded_without_download(self):
        torch.manual_seed(9)
        source = build_resnet18(pretrained=False)
        with torch.no_grad():
            source.fc.bias.copy_(torch.arange(8, dtype=torch.float32))
            source.bn1.running_mean.fill_(0.25)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "initial.pt"
            torch.save({"model": source.state_dict(), "epoch": 19, "labels": LABELS}, path)
            with patch("src.train.build_model", wraps=train.build_model) as factory:
                initialized, metadata = train.initialize_model(pd_config(pretrained=True, init_checkpoint=str(path)))
            factory.assert_called_once_with("resnet18", pretrained=False)
            for name, expected in source.state_dict().items():
                torch.testing.assert_close(initialized.state_dict()[name], expected, rtol=0, atol=0)
            self.assertEqual(metadata["init_checkpoint_epoch"], 19)
            self.assertEqual(metadata["init_checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            torch.save({"model": source.state_dict(), "labels": list(reversed(LABELS))}, path)
            with self.assertRaisesRegex(ValueError, "class order"):
                train.initialize_model(pd_config(init_checkpoint=str(path)))

    def test_adaptation_updates_all_layers_at_requested_rates_with_fresh_optimizer(self):
        model = build_resnet18(pretrained=False)
        labels = torch.arange(8)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.randn(8, 3, 64, 64), labels), batch_size=4)
        frame = pd.DataFrame({"label_idx": labels.numpy()})
        observed = []
        real_epoch = train.train_one_epoch

        def observe(model, loader, criterion, optimizer, scaler, device, **kwargs):
            observed.append({"rates": [g["lr"] for g in optimizer.param_groups],
                             "fresh": len(optimizer.state) == 0,
                             "trainable": all(p.requires_grad for p in model.parameters()),
                             "weights": criterion.weight.detach().cpu().clone(),
                             "frozen_bn": kwargs.get("freeze_batch_norm")})
            return real_epoch(model, loader, criterion, optimizer, scaler, device, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch("src.resnet18.train_one_epoch", side_effect=observe), \
             contextlib.redirect_stdout(io.StringIO()):
            train.fit_network(model, pd_config(), frame, loader, loader, Path(tmp) / "best.pt", torch.device("cpu"), 1)
        self.assertEqual(observed[0]["rates"], [0.0001, 0.00001])
        self.assertTrue(observed[0]["fresh"])
        self.assertTrue(observed[0]["trainable"])
        self.assertFalse(observed[0]["frozen_bn"])
        torch.testing.assert_close(observed[0]["weights"], torch.ones(8))
        self.assertIsNotNone(model.conv1.weight.grad)

    def test_end_to_end_adaptation_isolated_results_and_offline_reevaluation(self):
        original = original_manifest()
        derived = build_plantdoc_manifest(original)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            images = root / "images"
            for row in derived.itertuples(index=False):
                path = images / row.path
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (256, 256), (30 * row.label_idx, 80, 120)).save(path)
            manifest = root / "manifest_plantdoc.csv"
            derived.to_csv(manifest, index=False)
            prior_results = root / "outputs/results.csv"
            prior_results.parent.mkdir()
            prior_results.write_text("previous runs stay untouched\n")
            initial = root / "initial.pt"
            source = build_resnet18(pretrained=False)
            torch.save({"model": source.state_dict(), "epoch": 19}, initial)
            expected_head = source.fc.weight.detach().clone()
            expected_hash = hashlib.sha256(initial.read_bytes()).hexdigest()
            cfg = pd_config(manifest=str(manifest), data_dir=str(images),
                            output_dir=str(root / "outputs/plantdoc_adaptation"),
                            init_checkpoint=str(initial), pretrained=True)
            real_fit = train.fit_network

            def observe_fit(model, *args):
                torch.testing.assert_close(model.fc.weight, expected_head, rtol=0, atol=0)
                # The caller supplies only the PD training and validation partitions.
                supplied_train = args[1]
                self.assertTrue(supplied_train.source.eq("plantdoc").all())
                self.assertTrue(supplied_train.orig_split.eq("train").all())
                return real_fit(model, *args)

            with patch("src.train.get_device", return_value=torch.device("cpu")), \
                 patch("src.train.fit_network", side_effect=observe_fit):
                run = train.train_run(cfg, 0)
            saved = yaml.safe_load((run / "config.yaml").read_text())
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertEqual(saved["n_train"], 32)
            self.assertEqual(saved["n_val"], 8)
            self.assertEqual(saved["init_checkpoint_epoch"], 19)
            self.assertEqual(saved["init_checkpoint_sha256"], expected_hash)
            self.assertEqual(pd.read_csv(run / "history.csv")["stage"].tolist(), ["finetune"])
            self.assertNotIn("domain_gap", metrics)
            self.assertNotIn("plantdoc_field", metrics)
            self.assertEqual(metrics["plantdoc_official_test"]["n_images"], 8)
            self.assertTrue((run / "confusion_plantdoc_official_test.png").exists())
            self.assertEqual(prior_results.read_text(), "previous runs stay untouched\n")
            self.assertEqual(hashlib.sha256(initial.read_bytes()).hexdigest(), expected_hash)
            results_file = Path(cfg["output_dir"]) / "results.csv"
            self.assertEqual(pd.read_csv(results_file)["eval_set"].tolist(), ["plantdoc_official_test"])
            # Re-evaluation needs only the saved run checkpoint, not the initial one.
            initial.unlink()
            with patch("src.train.get_device", return_value=torch.device("cpu")):
                again = train.evaluate_run(run)
            self.assertEqual(again["plantdoc_official_test"], metrics["plantdoc_official_test"])
            self.assertEqual(len(pd.read_csv(results_file)), 1)
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                train.evaluate_run(run)


if __name__ == "__main__":
    unittest.main()

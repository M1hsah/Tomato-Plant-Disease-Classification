"""Offline regression tests; synthetic images verify the pipeline, not accuracy.

Run from the repository root: python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from src import train
from src.prepare import LABELS, NUM_CLASSES
from src.resnet18 import build_resnet18, fit_resnet18
from src.training import macro_f1, make_criterion, train_one_epoch


class ResNet18Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    @staticmethod
    def epoch_without_gradients(model, loader, criterion, optimizer, scaler, device, **kwargs):
        """Advance the optimizer for stopping tests that supply validation scores."""
        optimizer.step()
        return 1.0, 0.5

    def test_model_shape_parameter_count_and_checkpoint_roundtrip(self):
        torch.manual_seed(0)
        model = build_resnet18(pretrained=False).eval()
        self.assertEqual(train.count_params(model), 11_180_616)
        images = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            expected = model(images)
        self.assertEqual(tuple(expected.shape), (2, NUM_CLASSES))
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict()}, buffer)
        buffer.seek(0)
        restored = build_resnet18(pretrained=False).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True)["model"])
        with torch.no_grad():
            torch.testing.assert_close(expected, restored(images), rtol=0, atol=0)

    def test_pretrained_builder_requests_pinned_weights_and_reports_failure(self):
        with patch("src.resnet18.resnet18", return_value=resnet18(weights=None)) as factory:
            build_resnet18()
        factory.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)
        with patch("src.resnet18.resnet18", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "Could not load ResNet18 ImageNet weights"):
                build_resnet18()

    def test_freeze_unfreeze_updates_bn_and_keeps_optimizer_state(self):
        torch.manual_seed(1)
        model = build_resnet18(pretrained=False)
        loader = DataLoader(TensorDataset(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3])),
                            batch_size=2)
        frame = pd.DataFrame({"label_idx": [0, 1, 2, 3]})
        cfg = {**train.DEFAULT_CONFIG, "warmup_epochs": 1}
        observed = []

        def observe_epoch(model, *args, **kwargs):
            optimizer = args[2]
            conv_before = model.conv1.weight.detach().clone()
            bn_before = model.bn1.running_mean.clone()
            head_before = model.fc.weight.detach().clone()
            result = train_one_epoch(model, *args, **kwargs)
            observed.append({
                "conv_changed": not torch.equal(conv_before, model.conv1.weight),
                "bn_changed": not torch.equal(bn_before, model.bn1.running_mean),
                "head_changed": not torch.equal(head_before, model.fc.weight),
                "step": optimizer.state[model.fc.weight]["step"].item(),
            })
            return result

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            with patch("src.resnet18.train_one_epoch", side_effect=observe_epoch):
                _, _, history, _ = fit_resnet18(
                    model, cfg, frame, loader, loader, Path(tmp) / "best.pt", torch.device("cpu"), 3)
        self.assertFalse(observed[0]["conv_changed"])
        self.assertFalse(observed[0]["bn_changed"])
        self.assertTrue(observed[0]["head_changed"])
        self.assertTrue(observed[1]["conv_changed"])
        self.assertTrue(observed[1]["bn_changed"])
        self.assertEqual([row["step"] for row in observed], [2, 4, 6])
        self.assertEqual([row["stage"] for row in history], ["head", "finetune", "finetune"])
        self.assertEqual(history[0]["backbone_lr"], 0)
        self.assertEqual(history[1]["head_lr"], 0.001)
        self.assertEqual(history[1]["backbone_lr"], 0.0001)
        self.assertAlmostEqual(history[2]["head_lr"], 0.0005)
        self.assertAlmostEqual(history[2]["backbone_lr"], 0.00005)

    def test_early_stopping_waits_for_finetuning_and_keeps_global_best(self):
        cfg = {**train.DEFAULT_CONFIG, "warmup_epochs": 3, "patience": 2}
        probs, labels = np.eye(NUM_CLASSES), np.arange(NUM_CLASSES)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            checkpoint = Path(tmp) / "best.pt"
            with patch("src.resnet18.train_one_epoch", side_effect=self.epoch_without_gradients), \
                 patch("src.resnet18.predict", return_value=(probs, labels)), \
                 patch("src.resnet18.macro_f1", side_effect=[0.9, 0.8, 0.7, 0.6, 0.5]):
                # This test isolates stopping/checkpoint selection from gradient training.
                best, epoch, history, _ = fit_resnet18(
                    build_resnet18(pretrained=False), cfg, None, None, None,
                    checkpoint, torch.device("cpu"), 8)
            self.assertEqual((best, epoch), (0.9, 1))
            self.assertEqual(len(history), 5)
            self.assertEqual(torch.load(checkpoint, weights_only=True)["epoch"], 1)

    def test_zero_warmup_and_short_debug_runs(self):
        probs, labels = np.eye(NUM_CLASSES), np.arange(NUM_CLASSES)
        for warmup, expected_stage in [(0, "finetune"), (3, "head")]:
            with self.subTest(warmup=warmup), tempfile.TemporaryDirectory() as tmp:
                cfg = {**train.DEFAULT_CONFIG, "warmup_epochs": warmup}
                with patch("src.resnet18.train_one_epoch", side_effect=self.epoch_without_gradients), \
                     patch("src.resnet18.predict", return_value=(probs, labels)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    _, _, history, _ = fit_resnet18(
                        build_resnet18(pretrained=False), cfg, None, None, None,
                        Path(tmp) / "best.pt", torch.device("cpu"), 1)
                self.assertEqual(history[0]["stage"], expected_stage)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_cuda_batch32_two_stages(self):
        device = torch.device("cuda")
        torch.manual_seed(2)
        model = build_resnet18(pretrained=False).to(device)
        labels = torch.arange(32) % NUM_CLASSES
        loader = DataLoader(TensorDataset(torch.randn(32, 3, 224, 224), labels), batch_size=32)
        cfg = {**train.DEFAULT_CONFIG, "warmup_epochs": 1}
        torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            _, _, history, _ = fit_resnet18(
                model, cfg, pd.DataFrame({"label_idx": labels.numpy()}), loader, loader,
                Path(tmp) / "best.pt", device, 2)
        self.assertEqual([row["stage"] for row in history], ["head", "finetune"])
        self.assertTrue(all(np.isfinite(row["train_loss"]) for row in history))
        self.assertIsNotNone(model.conv1.weight.grad)
        print(f"\nCUDA batch32 peak allocated: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB; "
              f"peak reserved: {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB")

    def test_notebook_training_curves_include_more_than_six_runs(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "results.ipynb").read_text(encoding="utf-8"))
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if "run_dirs = [d for" in "".join(cell["source"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, figures = root / "runs", root / "figures"
            figures.mkdir()
            for idx in range(7):
                run = runs / f"E3_resnet18_s{idx}"
                run.mkdir(parents=True)
                pd.DataFrame({"epoch": [1, 2], "train_loss": [1.0, 0.8],
                              "train_acc": [0.2, 0.4], "val_acc": [0.1, 0.3],
                              "val_macro_f1": [0.1, 0.2]}).to_csv(run / "history.csv", index=False)
            namespace = {"RUNS": runs, "FIGURES": figures, "RUN_COLORS": ["blue"] * 6,
                         "cycle": cycle, "pd": pd, "plt": train.plt}
            with patch.object(train.plt, "show"):
                exec(compile(source, "results.ipynb:training_curves", "exec"), namespace)
            self.assertEqual(len(namespace["axes"][0].lines), 7)
            self.assertTrue((figures / "training_curves.png").exists())
            train.plt.close(namespace["fig"])

    def test_shared_loss_and_macro_f1_preserve_baseline_rules(self):
        labels = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7])
        frame = pd.DataFrame({"label_idx": labels})
        self.assertIsNone(make_criterion(frame, 250, torch.device("cpu")).weight)
        weight = make_criterion(frame, None, torch.device("cpu")).weight
        self.assertAlmostEqual(weight[0].item() * 2, weight[1].item())
        truth, preds = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1])
        self.assertAlmostEqual(macro_f1(truth, preds), f1_score(
            truth, preds, labels=range(NUM_CLASSES), average="macro", zero_division=0))

    def test_configs_match_except_augmentation(self):
        root = Path(__file__).resolve().parents[1]
        none = train.load_config(root / "configs/E3_resnet18_none.yaml")
        standard = train.load_config(root / "configs/E3_resnet18_standard.yaml")
        self.assertEqual(none["aug"], "none")
        self.assertEqual(standard["aug"], "standard")
        self.assertEqual({k: v for k, v in none.items() if k != "aug"},
                         {k: v for k, v in standard.items() if k != "aug"})

    def test_end_to_end_all_models_and_offline_reevaluation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / "images"
            data.mkdir()
            rows = []
            rng = np.random.default_rng(0)
            for source, split, original in [
                ("plantvillage", "train", ""), ("plantvillage", "val", ""),
                ("plantvillage", "test", ""), ("plantdoc", "field_test", "train"),
                ("plantdoc", "field_test", "test"),
            ]:
                for idx, label in enumerate(LABELS):
                    filename = f"{len(rows)}.png"
                    Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(data / filename)
                    rows.append({"path": filename, "source": source, "split": split, "orig_split": original,
                                 "label": label, "label_idx": idx, "group_id": filename})
            manifest = root / "manifest.csv"
            pd.DataFrame(rows).to_csv(manifest, index=False)
            outputs = root / "outputs"
            cfg = {**train.DEFAULT_CONFIG, "experiment": "smoke", "pretrained": False,
                   "num_workers": 0, "batch_size": 8, "n_bootstrap": 10,
                   "manifest": str(manifest), "data_dir": str(data), "output_dir": str(outputs)}
            resnet_run = None
            for model in ["resnet18", "simple_cnn", "majority"]:
                with self.subTest(model=model), patch("src.train.get_device", return_value=torch.device("cpu")):
                    model_cfg = {**cfg, "model": model, "cap": None if model == "majority" else 250}
                    run = train.train_run(model_cfg, 0, debug=True)
                    metrics = json.loads((run / "metrics.json").read_text())
                    for eval_set, expected_n in zip(train.EVAL_SETS, [8, 16, 8]):
                        self.assertEqual(metrics[eval_set]["n_images"], expected_n)
                        self.assertEqual(set(LABELS) - metrics[eval_set]["per_class"].keys(), set())
                        self.assertTrue((run / f"confusion_{eval_set}.png").exists())
                        self.assertTrue((run / f"report_{eval_set}.txt").exists())
                        confusion = pd.read_csv(run / f"confusion_{eval_set}.csv", index_col=0)
                        self.assertEqual(list(confusion.columns), LABELS)
                        self.assertEqual(confusion.to_numpy().sum(), expected_n)
                    self.assertAlmostEqual(metrics["domain_gap"], metrics["plantvillage_test"]["macro_f1"]
                                           - metrics["plantdoc_field"]["macro_f1"])
                    if model == "resnet18":
                        resnet_run, original_metrics = run, metrics
            self.assertFalse((outputs / "results.csv").exists())

            # Pretend this was an actual pretrained run. Re-evaluation must still
            # construct with weights=None and work without network access.
            config_file = resnet_run / "config.yaml"
            saved = yaml.safe_load(config_file.read_text())
            saved.update(pretrained=True, debug=False)
            config_file.write_text(yaml.safe_dump(saved))

            def offline_factory(*, weights):
                self.assertIsNone(weights)
                return resnet18(weights=None)

            with patch("src.train.get_device", return_value=torch.device("cpu")), \
                 patch("src.resnet18.resnet18", side_effect=offline_factory):
                for _ in range(2):
                    metrics = train.evaluate_run(resnet_run)
            for eval_set in train.EVAL_SETS:
                self.assertEqual(metrics[eval_set], original_metrics[eval_set])
            results = pd.read_csv(outputs / "results.csv")
            self.assertEqual(len(results), 3)  # repeat evaluation replaces, not duplicates
            self.assertEqual(set(results["eval_set"]), set(train.EVAL_SETS))


if __name__ == "__main__":
    unittest.main()

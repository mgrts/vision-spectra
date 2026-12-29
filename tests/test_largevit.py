"""Track B of the large-ViT study: cells, paired data order, augmentation and the runner."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import pickle
import socketserver
import threading
from pathlib import Path
from typing import ClassVar

import mlflow
import numpy as np
import pytest
import torch

from tests.largevit_helpers import SIZE
from tests.largevit_helpers import tiny_cell as _tiny_cell
from tests.largevit_helpers import write_dataset as _write_dataset
from vision_spectra.data import batch_augment
from vision_spectra.data import medmnist_large as large
from vision_spectra.experiments import run_largevit as lv
from vision_spectra.experiments.run_spectral_analysis import (
    LARGEVIT_FEWER_SEEDS,
    LARGEVIT_PILOT_SEED,
    LARGEVIT_REFERENCE_STEPS,
    LARGEVIT_SEEDS,
    LARGEVIT_TRAIN_SIZE,
    ScenarioConfig,
    build_largevit_configs,
    build_study_set,
    expected_total_steps,
    largevit_log_steps,
    run_scenario_experiment,
)


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    _write_dataset(root, "pathmnist", classes=9, channels=3)
    _write_dataset(root, "octmnist", classes=4, channels=1, n_train=60)
    return root


def _run(cell: ScenarioConfig, tmp_path: Path, data_root: Path, store: str = "mlruns", **kw):
    return lv.run_cell(
        cell,
        kw.pop("seed", 42),
        torch.device("cpu"),
        output_dir=tmp_path / store,
        data_root=data_root,
        resume_root=tmp_path / f"resume_{store}",
        loader_workers=0,
        evaluate_test=kw.pop("evaluate_test", False),
        **kw,
    )


def _final_state(tmp_path: Path, store: str, run_id: str) -> dict[str, torch.Tensor]:
    mlflow.set_tracking_uri(str(tmp_path / store))
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model/final.pt")
    return torch.load(path, weights_only=True)["state_dict"]


class TestCells:
    def test_design_of_the_main_set(self):
        cells = build_study_set("largevit")
        assert len(cells) == 14
        assert sum(len(c.seeds) for c in cells) == 74
        by_name = {c.name: c for c in cells}
        assert len(by_name) == 14
        for short in ("path", "oct"):
            assert by_name[f"s16_{short}_s"].seeds == LARGEVIT_SEEDS
            assert by_name[f"s16_{short}_quarter"].seeds == LARGEVIT_SEEDS
            assert by_name[f"s16_{short}_quarter"].total_steps == LARGEVIT_REFERENCE_STEPS // 4
            assert by_name[f"s16_{short}_4s"].total_steps == 4 * LARGEVIT_REFERENCE_STEPS
            assert by_name[f"s16_{short}_4s"].seeds == LARGEVIT_FEWER_SEEDS
            assert by_name[f"s16_{short}_lrhalf"].learning_rate == 5e-5
            assert by_name[f"s16_{short}_lrdouble"].learning_rate == 2e-4
            sgd = by_name[f"s16_{short}_sgd"]
            assert (sgd.optimizer, sgd.weight_decay, sgd.momentum) == ("sgd", 0.0, 0.9)
            assert by_name[f"b16_{short}_s"].embed_dim == 768
            assert len(by_name[f"b16_{short}_s"].seeds) == 1
        assert LARGEVIT_SEEDS[:5] == LARGEVIT_FEWER_SEEDS

    def test_one_recipe_for_both_data_sets(self):
        cells = {c.name: c for c in build_study_set("largevit")}
        skip = {"scenario", "dataset_name", "num_classes", "description"}
        for name, cell in cells.items():
            if "_path_" not in name:
                continue
            twin = cells[name.replace("_path_", "_oct_")]
            for field, value in vars(cell).items():
                if field not in skip:
                    assert getattr(twin, field) == value, (name, field)

    def test_every_cell_is_step_based_at_224(self):
        for cell in build_study_set("largevit") + build_study_set("largevit-pilot"):
            assert cell.total_steps and cell.image_size == 224 and cell.patch_size == 16
            assert cell.warmup_steps == round(0.1 * cell.total_steps)
            assert cell.train_subsample == LARGEVIT_TRAIN_SIZE
            assert cell.batch_size == 64 and cell.precision == "fp32"
            assert cell.log_steps[0] == 0 and cell.log_steps[-1] == cell.total_steps
            assert expected_total_steps(cell) == cell.total_steps

    def test_step_grid_is_shared_between_budgets(self):
        short = set(largevit_log_steps(17_500))
        reference = set(largevit_log_steps(70_000))
        long = set(largevit_log_steps(280_000))
        assert short <= reference <= long
        assert {0, 250, 500, 1000, 16_000, 17_500} <= short
        assert {70_000, 128_000, 256_000, 280_000} <= long

    def test_pilot_cells_use_no_replicate_seed_and_keep_no_checkpoint(self):
        pilots = build_study_set("largevit-pilot")
        assert len(pilots) == 6
        for cell in pilots:
            assert (
                cell.seeds == [LARGEVIT_PILOT_SEED] and LARGEVIT_PILOT_SEED not in LARGEVIT_SEEDS
            )
            assert cell.study_set == "largevit-pilot" and not cell.save_checkpoint

    def test_mixed_precision_adds_a_full_precision_pair(self):
        cells = build_largevit_configs(precision="amp")
        controls = [c for c in cells if c.precision == "fp32"]
        assert len(cells) == 16 and len(controls) == 2
        assert {c.name for c in controls} == {"s16_path_s_fp32", "s16_oct_s_fp32"}

    def test_epoch_runner_refuses_a_step_based_cell(self, tmp_path):
        cell = build_study_set("largevit")[0]
        with pytest.raises(ValueError, match="largevit run"):
            run_scenario_experiment(cell, 42, torch.device("cpu"), tmp_path)

    def test_unknown_precision_is_refused(self):
        with pytest.raises(ValueError, match="precision"):
            _tiny_cell(precision="bf16")


class TestData:
    def test_prepare_checks_the_md5_and_unpacks(self, tmp_path, monkeypatch):
        root = tmp_path / "raw"
        root.mkdir()
        arrays = {}
        for split, n in (("train", 10), ("val", 4), ("test", 3)):
            arrays[f"{split}_images"] = np.full((n, 8, 8), 7, dtype=np.uint8)
            arrays[f"{split}_labels"] = np.zeros((n, 1), dtype=np.uint8)
        archive = root / "octmnist_224.npz"
        np.savez_compressed(archive, **arrays)
        md5 = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
        info = {
            "name": "octmnist",
            "url": "file://unused",
            "md5": md5,
            "n_channels": 1,
            "n_classes": 4,
            "n_samples": {"train": 10, "val": 4, "test": 3},
            "license": "CC BY 4.0",
            "task": "multi-class",
        }
        monkeypatch.setattr(large, "source_info", lambda _name: info)
        manifest = large.prepare("octmnist", root, download=False)
        assert manifest["source_md5"] == md5
        assert manifest["arrays"]["train_images"]["shape"] == [10, 8, 8]
        data = large.LargeMedMNIST.open("octmnist", root)
        assert data.size("train") == 10 and data.labels["val"].shape == (4,)
        stamp = (root / "octmnist" / "train_images.npy").stat().st_mtime_ns
        assert large.prepare("octmnist", root, download=False) == manifest
        assert (root / "octmnist" / "train_images.npy").stat().st_mtime_ns == stamp

        monkeypatch.setattr(large, "source_info", lambda _name: {**info, "md5": "0" * 32})
        with pytest.raises(large.DataPreparationError, match="MD5"):
            large.prepare("octmnist", root, download=False)

    def test_prepare_refuses_a_wrong_number_of_images(self, tmp_path, monkeypatch):
        root = tmp_path / "raw"
        root.mkdir()
        arrays = {}
        for split in large.SPLITS:
            arrays[f"{split}_images"] = np.zeros((3, 4, 4), dtype=np.uint8)
            arrays[f"{split}_labels"] = np.zeros((3, 1), dtype=np.uint8)
        archive = root / "octmnist_224.npz"
        np.savez_compressed(archive, **arrays)
        md5 = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
        info = {
            "url": "",
            "md5": md5,
            "n_channels": 1,
            "n_classes": 4,
            "n_samples": {"train": 5, "val": 3, "test": 3},
            "license": "",
        }
        monkeypatch.setattr(large, "source_info", lambda _name: info)
        with pytest.raises(large.DataPreparationError, match="expected"):
            large.prepare("octmnist", root, download=False)

    def test_batch_positions_are_a_function_of_seed_and_step(self):
        n, batch = 100, 8
        first = [large.batch_positions(42, s, n, batch) for s in range(30)]
        again = [large.batch_positions(42, s, n, batch) for s in range(30)]
        assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
        one_pass = np.concatenate(first[:12])  # 100 // 8 = 12 batches in a pass
        assert len(set(one_pass.tolist())) == 96
        assert not np.array_equal(first[0], first[12])
        assert not np.array_equal(first[0], large.batch_positions(43, 0, n, batch))
        with pytest.raises(ValueError):
            large.batch_positions(42, 0, 4, 8)

    def test_two_data_sets_of_a_replicate_use_the_same_positions(self, data_root):
        path = large.LargeMedMNIST.open("pathmnist", data_root)
        oct_ = large.LargeMedMNIST.open("octmnist", data_root)
        a = large.TrainBatches(path, 42, 48, 8, 0, 20)
        b = large.TrainBatches(oct_, 42, 48, 8, 0, 20)
        assert len(a.subset) == len(b.subset) == 48
        assert np.array_equal(a.subset, np.arange(48))  # all of the smaller data set
        assert len(set(b.subset.tolist())) == 48 and b.subset.max() < 60
        for step in range(20):
            pos_a = np.searchsorted(a.subset, a.indices(step))
            pos_b = np.searchsorted(b.subset, b.indices(step))
            assert np.array_equal(pos_a, pos_b)
        assert not np.array_equal(b.subset, large.TrainBatches(oct_, 142, 48, 8, 0, 20).subset)

    def test_batches_hold_the_images_of_their_indices(self, data_root):
        data = large.LargeMedMNIST.open("pathmnist", data_root)
        batches = large.TrainBatches(data, 42, 48, 8, first_step=3, last_step=9)
        assert len(batches) == 6
        images, labels = batches[2]
        indices = batches.indices(5)
        assert images.shape == (8, SIZE, SIZE, 3) and images.dtype == torch.uint8
        assert np.array_equal(
            images.numpy(), data.images["train"][np.sort(indices)][np.argsort(np.argsort(indices))]
        )
        assert np.array_equal(labels.numpy(), data.labels["train"][indices])
        grey = large.TrainBatches(large.LargeMedMNIST.open("octmnist", data_root), 42, 48, 8, 0, 4)
        assert grey[0][0].shape == (8, SIZE, SIZE, 1)

    def test_evaluation_covers_the_split_once(self, data_root):
        data = large.LargeMedMNIST.open("pathmnist", data_root)
        batches = large.EvalBatches(data, "val", 5)
        assert len(batches) == 4
        assert sum(len(batches[i][1]) for i in range(len(batches))) == 16
        subset = large.EvalBatches(data, "val", 5, indices=np.array([1, 3, 5]))
        assert np.array_equal(subset[0][1].numpy(), data.labels["val"][[1, 3, 5]])
        assert np.array_equal(large.eval_subset(16, 100), np.arange(16))
        assert len(large.eval_subset(16, 6)) == 6

    def test_a_pickled_data_set_does_not_carry_the_images(self, data_root):
        data = large.LargeMedMNIST.open("pathmnist", data_root)
        batches = large.TrainBatches(data, 42, 48, 8, 0, 4)
        batches[0]  # opens the memory map
        restored = pickle.loads(pickle.dumps(batches))
        assert len(pickle.dumps(batches)) < data.images["train"].nbytes // 4
        assert torch.equal(restored[1][0], batches[1][0])


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves ``payload`` with HTTP ranges; fails as many requests as ``fail`` has entries."""

    payload = b""
    fail: ClassVar[list[int]] = []
    requests: ClassVar[list[str]] = []

    def log_message(self, *_args) -> None:
        pass

    def do_HEAD(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        spec = self.headers["Range"]
        type(self).requests.append(spec)
        if type(self).fail:
            type(self).fail.pop()
            self.send_response(503)
            self.end_headers()
            return
        start, end = (int(v) for v in spec.removeprefix("bytes=").split("-"))
        body = self.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestDownload:
    @pytest.fixture
    def server(self):
        handler = type("Handler", (_RangeHandler,), {"fail": [], "requests": []})
        handler.payload = (
            np.random.default_rng(3).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
        )
        httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)  # no name lookup
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield handler, f"http://127.0.0.1:{httpd.server_address[1]}/file.npz"
        httpd.shutdown()
        httpd.server_close()

    def test_ranges_are_assembled_and_failed_requests_repeated(self, tmp_path, server):
        handler, url = server
        handler.fail.extend([1, 1, 1])
        dest = large.download_archive(
            url, tmp_path / "file.npz", connections=4, segment_bytes=65_536
        )
        assert dest.read_bytes() == handler.payload
        assert len(handler.requests) == 5 + 3
        assert not (tmp_path / "file.npz.part").exists()
        assert not (tmp_path / "file.npz.part.json").exists()

    def test_a_partial_download_fetches_only_what_is_missing(self, tmp_path, server):
        handler, url = server
        buffer = bytearray(len(handler.payload))
        buffer[: 2 * 65_536] = handler.payload[: 2 * 65_536]
        (tmp_path / "file.npz.part").write_bytes(bytes(buffer))
        state = {"total": len(handler.payload), "segment_bytes": 65_536, "done": [0, 1]}
        (tmp_path / "file.npz.part.json").write_text(json.dumps(state))
        dest = large.download_archive(
            url, tmp_path / "file.npz", connections=2, segment_bytes=65_536
        )
        assert dest.read_bytes() == handler.payload
        assert sorted(handler.requests) == sorted(
            ["bytes=131072-196607", "bytes=196608-262143", "bytes=262144-299999"]
        )

    def test_a_map_for_another_file_is_not_trusted(self, tmp_path, server):
        handler, url = server
        (tmp_path / "file.npz.part").write_bytes(b"x" * 10)
        state = {"total": 10, "segment_bytes": 65_536, "done": [0]}
        (tmp_path / "file.npz.part.json").write_text(json.dumps(state))
        dest = large.download_archive(
            url, tmp_path / "file.npz", connections=3, segment_bytes=65_536
        )
        assert dest.read_bytes() == handler.payload and len(handler.requests) == 5


def test_labels_are_read_when_a_split_is_first_used(data_root):
    data = large.LargeMedMNIST.open("pathmnist", data_root)
    assert set(data.labels) == set()
    assert data.labels["val"].dtype == np.int64 and data.labels["val"].shape == (16,)
    assert set(data.labels) == {"val"}
    restored = pickle.loads(pickle.dumps(data.labels))
    assert restored["train"].shape == (48,) and "test" not in restored
    with pytest.raises(KeyError):
        data.labels["other"]


class TestAugmentation:
    def _images(self, channels: int = 3) -> torch.Tensor:
        generator = torch.Generator().manual_seed(1)
        return torch.randint(0, 256, (4, 16, 16, channels), dtype=torch.uint8, generator=generator)

    def test_shape_range_and_determinism(self):
        images = self._images()
        a = batch_augment.augment(images, batch_augment.step_generator(42, 7, 0))
        b = batch_augment.augment(images, batch_augment.step_generator(42, 7, 0))
        c = batch_augment.augment(images, batch_augment.step_generator(42, 8, 0))
        assert a.shape == (4, 3, 16, 16) and a.dtype == torch.float32
        assert float(a.min()) >= -1.0 and float(a.max()) <= 1.0
        assert torch.equal(a, b) and not torch.equal(a, c)

    def test_grey_images_get_three_equal_channels(self):
        out = batch_augment.augment(self._images(1), batch_augment.step_generator(1, 1, 0))
        assert out.shape == (4, 3, 16, 16)
        assert torch.equal(out[:, 0], out[:, 1]) and torch.equal(out[:, 0], out[:, 2])
        plain = batch_augment.prepare_eval(self._images(1))
        assert torch.allclose(plain[:, 0] * 0.5 + 0.5, self._images(1)[..., 0] / 255.0)

    def test_identity_parameters_return_the_input(self):
        x = batch_augment.to_float(self._images())
        ones, zeros = torch.ones(4), torch.zeros(4)
        params = {
            "flip": torch.zeros(4, dtype=torch.bool),
            "angle": zeros,
            "shift_x": zeros,
            "shift_y": zeros,
            "scale": ones,
        }
        theta = batch_augment.affine_matrices(params)
        grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
        same = torch.nn.functional.grid_sample(x, grid, align_corners=False)
        assert torch.allclose(same, x, atol=1e-5)
        params["flip"] = torch.ones(4, dtype=torch.bool)
        grid = torch.nn.functional.affine_grid(
            batch_augment.affine_matrices(params), list(x.shape), align_corners=False
        )
        mirrored = torch.nn.functional.grid_sample(x, grid, align_corners=False)
        assert torch.allclose(mirrored, x.flip(-1), atol=1e-5)

    def test_parameters_stay_inside_their_ranges(self):
        params = batch_augment.draw_parameters(2000, batch_augment.step_generator(3, 3, 0))
        assert float(params["angle"].abs().max()) <= math.radians(15.0)
        assert float(params["scale"].min()) >= 0.9 and float(params["scale"].max()) <= 1.1
        assert float(params["shift_x"].abs().max()) <= 0.1
        assert float(params["contrast"].min()) >= 0.8 and float(params["brightness"].max()) <= 1.2
        assert 0.4 < float(params["flip"].float().mean()) < 0.6


class TestModelAndSchedule:
    def test_block_weights_depend_on_the_seed_only(self):
        nine = lv.create_model(_tiny_cell(), 42)
        four = lv.create_model(_tiny_cell("octmnist", 4), 42)
        other = lv.create_model(_tiny_cell(), 43)
        for (name, a), (_, b) in zip(
            nine.named_parameters(), four.named_parameters(), strict=True
        ):
            if not name.startswith("head"):
                assert torch.equal(a, b), name
        assert nine.head.weight.shape == (9, 48) and four.head.weight.shape == (4, 48)
        assert float(nine.head.bias.abs().sum()) == 0.0
        assert not torch.equal(nine.blocks[0].attn.qkv.weight, other.blocks[0].attn.qkv.weight)

    def test_a_cell_that_contradicts_its_model_is_refused(self):
        with pytest.raises(ValueError, match="multiple of the patch"):
            lv.create_model(_tiny_cell(image_size=40), 42)

    def test_matrices_match_the_track_a_extraction(self):
        from vision_spectra.experiments.run_checkpoint_spectra import (
            matrices_from_timm_state_dict,
        )

        cell = next(c for c in build_study_set("largevit") if c.name == "s16_oct_s")
        model = lv.create_model(cell, 42)
        mine = lv.block_matrices(model)
        theirs = matrices_from_timm_state_dict(
            {k: v.numpy() for k, v in model.state_dict().items()}, "S/16"
        )
        assert sorted(mine) == sorted(theirs) and len(mine) == 72
        assert all(np.array_equal(mine[k], theirs[k]) for k in mine)

    def test_learning_rate_schedule(self):
        factors = [lv.lr_factor(s, 10, 100) for s in range(100)]
        assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0)
        assert factors[10] == pytest.approx(1.0)
        assert all(a >= b for a, b in zip(factors[10:], factors[11:], strict=False))
        assert 0.0 < factors[-1] < 0.001
        assert lv.lr_factor(100, 10, 100) == pytest.approx(0.0, abs=1e-12)
        assert lv.lr_factor(50, 10, 100, scheduler="none") == 1.0

    def test_spectral_summary_keeps_the_two_exponents_apart(self):
        rng = np.random.default_rng(0)
        values = {f"b00_{family}": np.sort(rng.random(40))[::-1] + 0.1 for family in lv.FAMILIES}
        initial = {name: lv.stable_rank_sv(s) for name, s in values.items()}
        summary = lv.spectral_summary(values, initial)
        assert summary["rel_stable_rank_change_mean"] == pytest.approx(0.0)
        assert summary["hill_mean"] != pytest.approx(summary["rank_decay_slope_mean"])
        assert set(summary) >= {"query/hill", "fc2/rel_stable_rank_change", "entropy_norm_mean"}
        halved = {n: 2.0 * v for n, v in initial.items()}
        assert lv.spectral_summary(values, halved)["rel_stable_rank_change_mean"] == (
            pytest.approx(-0.5)
        )

    def test_projection_arithmetic(self):
        cells = [_tiny_cell(total_steps=1000, log_steps=(0, 1000), seeds=[1, 2], batch_size=10)]
        hours = lv.project_hours(cells, {48: 100.0}, {48: 6.0})
        assert hours["runs"] == 2
        assert hours["train_hours"] == pytest.approx(2 * 1000 * 10 / 100.0 / 3600.0)
        assert hours["snapshot_hours"] == pytest.approx(2 * 3 * 6.0 / 3600.0)


class TestRunner:
    def test_run_logs_spectra_on_the_step_grid_and_is_skipped_afterwards(
        self, tmp_path, data_root
    ):
        result = _run(_tiny_cell(), tmp_path, data_root)
        assert result["status"] == "finished" and result["completed"] == 6
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        experiment = client.get_experiment_by_name("largevit_tiny_pathmnist")
        (run,) = client.search_runs([experiment.experiment_id])
        assert run.info.status == "FINISHED"
        params = run.data.params
        assert params["config_hash"] == result["config_hash"]
        assert params["seed"] == "42" and params["data_md5"] == "md5-of-pathmnist"
        assert {"git_commit", "git_dirty", "device", "torch", "total_steps"} <= set(params)
        for key in ("spectra/hill_mean", "spectra/rel_stable_rank_change_mean", "val/accuracy"):
            assert [m.step for m in client.get_metric_history(run.info.run_id, key)] == [0, 2, 6]
        first = client.get_metric_history(run.info.run_id, "spectra/rel_stable_rank_change_mean")
        assert first[0].value == pytest.approx(0.0)
        names = {a.path for a in client.list_artifacts(run.info.run_id, "spectra")}
        assert names == {f"spectra/step_{s:07d}.npz" for s in (0, 2, 6)}
        metrics = run.data.metrics
        assert {"final/val_accuracy", "wall_time_s", "images_per_s", "train/loss"} <= set(metrics)
        assert "final/test_accuracy" not in metrics
        stored = np.load(
            mlflow.artifacts.download_artifacts(
                run_id=run.info.run_id,
                artifact_path="spectra/step_0000006.npz",
                tracking_uri=str(tmp_path / "mlruns"),
            )
        )
        assert len(stored.files) == 12 and stored["b00_query"].dtype == np.float64
        state = _final_state(tmp_path, "mlruns", run.info.run_id)
        direct = lv.singular_values({"q": state["blocks.0.attn.qkv.weight"][:48].numpy()})["q"]
        assert np.allclose(stored["b00_query"], direct)

        again = _run(_tiny_cell(), tmp_path, data_root)
        assert again["status"] == "skipped" and again["reason"] == "finished"
        assert len(client.search_runs([experiment.experiment_id])) == 1
        assert not list((tmp_path / "resume_mlruns").rglob("resume.pt"))

    def test_the_test_split_is_read_only_when_asked(self, tmp_path, data_root):
        result = _run(_tiny_cell(), tmp_path, data_root, evaluate_test=True)
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        run = client.get_run(result["run_id"])
        assert 0.0 <= run.data.metrics["final/test_accuracy"] <= 100.0

    def test_the_test_split_follows_the_study_set(self, tmp_path, data_root):
        main = lv.run_cell(
            _tiny_cell(),
            42,
            torch.device("cpu"),
            output_dir=tmp_path / "mlruns",
            data_root=data_root,
            resume_root=tmp_path / "resume",
            loader_workers=0,
        )
        pilot = lv.run_cell(
            _tiny_cell(scenario="tiny_pilot", study_set="largevit-pilot"),
            42,
            torch.device("cpu"),
            output_dir=tmp_path / "mlruns",
            data_root=data_root,
            resume_root=tmp_path / "resume",
            loader_workers=0,
        )
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        assert "final/test_accuracy" in client.get_run(main["run_id"]).data.metrics
        assert "final/test_accuracy" not in client.get_run(pilot["run_id"]).data.metrics

    def test_a_stop_after_the_last_snapshot_keeps_the_validation_result(
        self, tmp_path, data_root, monkeypatch
    ):
        """The resume file of the last step exists, the run is not closed: nothing is lost."""
        real = lv.evaluate
        test_reads = []

        def failing(model, data, split, *args, **kwargs):
            if split == "test":
                test_reads.append("failed")
                raise RuntimeError("stopped while the test split was being read")
            return real(model, data, split, *args, **kwargs)

        monkeypatch.setattr(lv, "evaluate", failing)
        with pytest.raises(RuntimeError, match="stopped while"):
            _run(_tiny_cell(), tmp_path, data_root, evaluate_test=True)
        assert list((tmp_path / "resume_mlruns").rglob("resume.pt"))

        def counting(model, data, split, *args, **kwargs):
            if split == "test":
                test_reads.append("read")
            return real(model, data, split, *args, **kwargs)

        monkeypatch.setattr(lv, "evaluate", counting)
        result = _run(_tiny_cell(), tmp_path, data_root, evaluate_test=True)
        assert result["status"] == "finished" and test_reads == ["failed", "read"]
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        run = client.get_run(result["run_id"])
        at_last_step = client.get_metric_history(result["run_id"], "val/accuracy")[-1]
        assert at_last_step.step == 6
        assert run.data.metrics["final/val_accuracy"] == pytest.approx(at_last_step.value)
        assert len(client.get_metric_history(result["run_id"], "final/val_accuracy")) == 1
        experiment = client.get_experiment_by_name("largevit_tiny_pathmnist")
        assert len(client.search_runs([experiment.experiment_id])) == 1

    def test_the_test_split_is_not_read_twice(self, tmp_path, data_root, monkeypatch):
        real = lv.evaluate
        test_reads = []

        def counting(model, data, split, *args, **kwargs):
            if split == "test":
                test_reads.append(split)
            return real(model, data, split, *args, **kwargs)

        def failing(*_args, **_kwargs):
            raise RuntimeError("stopped while the final model was being stored")

        monkeypatch.setattr(lv, "evaluate", counting)
        monkeypatch.setattr(lv, "_log_final_model", failing)
        with pytest.raises(RuntimeError, match="stopped while"):
            _run(_tiny_cell(), tmp_path, data_root, evaluate_test=True)
        monkeypatch.undo()
        monkeypatch.setattr(lv, "evaluate", counting)
        result = _run(_tiny_cell(), tmp_path, data_root, evaluate_test=True)
        assert result["status"] == "finished" and test_reads == ["test"]
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        assert len(client.get_metric_history(result["run_id"], "final/test_accuracy")) == 1
        assert result["test_accuracy"] == pytest.approx(
            client.get_run(result["run_id"]).data.metrics["final/test_accuracy"]
        )

    def test_a_stop_during_the_first_snapshot_leaves_one_run(
        self, tmp_path, data_root, monkeypatch
    ):
        real = lv._log_snapshot

        def failing(*_args, **_kwargs):
            raise RuntimeError("stopped during the snapshot of step 0")

        monkeypatch.setattr(lv, "_log_snapshot", failing)
        with pytest.raises(RuntimeError, match="step 0"):
            _run(_tiny_cell(), tmp_path, data_root)
        monkeypatch.setattr(lv, "_log_snapshot", real)
        result = _run(_tiny_cell(), tmp_path, data_root)
        assert result["status"] == "finished"
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        experiment = client.get_experiment_by_name("largevit_tiny_pathmnist")
        (run,) = client.search_runs([experiment.experiment_id])
        assert run.info.run_id == result["run_id"] and run.info.status == "FINISHED"
        assert any(tag.startswith("resumed/step_") for tag in run.data.tags)

    def test_a_run_is_not_continued_on_another_device_or_in_another_store(
        self, tmp_path, data_root
    ):
        _run(_tiny_cell(), tmp_path, data_root, stop_after_steps=3)
        (path,) = (tmp_path / "resume_mlruns").rglob("resume.pt")
        with pytest.raises(ValueError, match="not in"):
            lv.run_cell(
                _tiny_cell(),
                42,
                torch.device("cpu"),
                output_dir=tmp_path / "another_store",
                data_root=data_root,
                resume_root=tmp_path / "resume_mlruns",
                loader_workers=0,
            )
        state = torch.load(path, weights_only=True)
        assert state["device"] == "cpu"
        state["device"] = "cuda"
        torch.save(state, path)
        with pytest.raises(ValueError, match="started on cuda"):
            _run(_tiny_cell(), tmp_path, data_root)

    def test_a_finished_run_of_another_recipe_is_not_taken_for_the_cell(self, tmp_path, data_root):
        """Same cell name, other learning rate: the readers must not mix the two."""
        design = _tiny_cell()
        other = _tiny_cell(learning_rate=5e-4)
        first = _run(design, tmp_path, data_root)
        second = _run(other, tmp_path, data_root)
        assert second["status"] == "finished" and second["run_id"] != first["run_id"]
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
        assert lv.latest_finished_runs(design)[42].info.run_id == first["run_id"]
        assert lv.latest_finished_runs(other)[42].info.run_id == second["run_id"]
        assert lv.latest_finished_runs(_tiny_cell(warmup_steps=1)) == {}

    def test_the_hash_covers_what_changes_a_run_and_not_its_label(self, monkeypatch):
        base = lv.run_config(_tiny_cell(), 42, "md5")
        assert lv.run_config(_tiny_cell(group="renamed"), 42, "md5") == base
        assert base["adam_betas"] == [0.9, 0.999]
        assert base["augmentation"] == batch_augment.settings()
        monkeypatch.setattr(batch_augment, "ROTATION_DEGREES", 30.0)
        changed = lv.run_config(_tiny_cell(), 42, "md5")
        assert lv.config_hash(changed) != lv.config_hash(base)

    def test_an_interrupted_run_continues_to_the_same_weights(self, tmp_path, data_root):
        whole = _run(_tiny_cell(), tmp_path, data_root, store="whole")
        part = _run(_tiny_cell(), tmp_path, data_root, store="parts", stop_after_steps=3)
        assert part["status"] == "interrupted" and part["completed"] == 3
        assert list((tmp_path / "resume_parts").rglob("resume.pt"))
        rest = _run(_tiny_cell(), tmp_path, data_root, store="parts")
        assert rest["status"] == "finished" and rest["run_id"] == part["run_id"]
        assert rest["config_hash"] == whole["config_hash"]
        a = _final_state(tmp_path, "whole", whole["run_id"])
        b = _final_state(tmp_path, "parts", rest["run_id"])
        assert a.keys() == b.keys()
        for name in a:
            assert torch.allclose(a[name], b[name], atol=1e-6), name
        client = mlflow.tracking.MlflowClient(str(tmp_path / "parts"))
        history = client.get_metric_history(rest["run_id"], "spectra/hill_mean")
        assert [m.step for m in history] == [0, 2, 6]
        assert client.get_run(rest["run_id"]).info.status == "FINISHED"

    def test_cells_of_a_replicate_start_from_the_same_block_spectra(self, tmp_path, data_root):
        a = _run(_tiny_cell(total_steps=2, log_steps=(0, 2)), tmp_path, data_root)
        b = _run(_tiny_cell("octmnist", 4, total_steps=2, log_steps=(0, 2)), tmp_path, data_root)
        uri = str(tmp_path / "mlruns")
        load = lambda r: np.load(  # noqa: E731
            mlflow.artifacts.download_artifacts(
                run_id=r["run_id"], artifact_path="spectra/step_0000000.npz", tracking_uri=uri
            )
        )
        first, second = load(a), load(b)
        assert all(np.array_equal(first[k], second[k]) for k in first.files)
        assert a["config_hash"] != b["config_hash"]

    def test_a_changed_setting_is_a_new_run(self, tmp_path, data_root):
        first = _run(_tiny_cell(total_steps=2, log_steps=(0, 2)), tmp_path, data_root)
        other = _run(
            _tiny_cell(total_steps=2, log_steps=(0, 2), learning_rate=2e-3), tmp_path, data_root
        )
        seed = _run(_tiny_cell(total_steps=2, log_steps=(0, 2)), tmp_path, data_root, seed=142)
        assert other["status"] == seed["status"] == "finished"
        assert len({first["config_hash"], other["config_hash"], seed["config_hash"]}) == 3

    def test_a_diverged_run_is_recorded_and_not_repeated(self, tmp_path, data_root):
        cell = _tiny_cell(learning_rate=1e30, warmup_steps=0)
        kwargs = {
            "device": torch.device("cpu"),
            "output_dir": tmp_path / "mlruns",
            "data_root": data_root,
            "resume_root": tmp_path / "resume",
            "loader_workers": 0,
        }
        (first,) = lv.run_set([cell], **kwargs)
        assert first["status"] == "diverged"
        client = mlflow.tracking.MlflowClient(str(tmp_path / "mlruns"))
        experiment = client.get_experiment_by_name("largevit_tiny_pathmnist")
        (run,) = client.search_runs([experiment.experiment_id])
        assert run.info.status == "FAILED" and run.data.tags["exclusion"] == "diverged"
        (second,) = lv.run_set([cell], **kwargs)
        assert second["status"] == "skipped" and second["reason"] == "diverged"
        assert not list((tmp_path / "resume").rglob("resume.pt"))

    def test_run_set_goes_replicate_by_replicate_and_reads_the_test_split(
        self, tmp_path, data_root
    ):
        cells = [
            _tiny_cell(total_steps=2, log_steps=(0, 2), seeds=[42, 142]),
            _tiny_cell("octmnist", 4, total_steps=2, log_steps=(0, 2), seeds=[42]),
        ]
        results = lv.run_set(
            cells,
            torch.device("cpu"),
            tmp_path / "mlruns",
            data_root,
            tmp_path / "resume",
            loader_workers=0,
        )
        order = [(r["cell"], r["seed"]) for r in results]
        assert order == [("tiny_pathmnist", 42), ("tiny_octmnist", 42), ("tiny_pathmnist", 142)]
        assert all(r["status"] == "finished" and "test_accuracy" in r for r in results)

    def test_timing_cell_is_a_different_run_without_a_checkpoint(self):
        cell = _tiny_cell()
        timing = lv.timing_cell(cell, 3)
        assert timing.total_steps == 3 and timing.log_steps == (0, 3)
        assert not timing.save_checkpoint and timing.study_set != lv.MAIN_SET
        assert timing.name != cell.name and cell.total_steps == 6

    def test_mixed_precision_needs_cuda(self, tmp_path, data_root):
        with pytest.raises(ValueError, match="CUDA"):
            _run(_tiny_cell(precision="amp"), tmp_path, data_root)


class TestRunOrder:
    def test_primary_cells_first_then_whole_replicates(self):
        cells = build_study_set("largevit")
        order = lv.run_order(cells)
        assert len(order) == 74 and len({(c.name, s) for c, s in order}) == 74
        tiers = [lv.run_tier(c) for c, _ in order]
        assert tiers == sorted(tiers)
        first = [(c.name, s) for c, s in order if lv.run_tier(c) == 0]
        assert len(first) == 32
        assert first[:4] == [
            ("s16_path_s", 42),
            ("s16_path_quarter", 42),
            ("s16_oct_s", 42),
            ("s16_oct_quarter", 42),
        ]
        assert [s for _, s in first] == sorted(s for _, s in first)
        last = [c.name for c, _ in order if lv.run_tier(c) == 2]
        assert len(last) == 10 and all(name.endswith("_4s") for name in last)
        middle = {c.group for c, _ in order if lv.run_tier(c) == 1}
        assert middle == {"B3", "B4", "B6"}

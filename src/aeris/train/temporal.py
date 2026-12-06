"""Train a paired Siamese control and temporal condition without opening test imagery."""

import hashlib
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset

from aeris.calibration.frozen import sha256
from aeris.config import ConfigError, load_config
from aeris.data.damage import cache_damage_crops, read_damage_crops
from aeris.data.images import normalize_rgb
from aeris.data.labels import DAMAGE_CLASS_NAMES
from aeris.eval.damage import damage_metrics
from aeris.models import temporal as temporal_model
from aeris.models.temporal import SiameseDamage
from aeris.train.common import git_commit, load_training_sources, training_loader, write_run_report
from aeris.train.damage import _class_counts, _save_logits, _train_epoch, score_damage

INPUTS = {
    "post-post": ("post_rgb", "post_rgb"),
    "pre-post": ("pre_rgb", "post_rgb"),
}


class PairedCrops(Dataset):
    def __init__(self, crops, pre: Path | None, post: Path, *, train: bool):
        self.crops, self.pre, self.post, self.train = crops, pre, post, train
        self._pre = self._post = None

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, index: int):
        if self._post is None:
            self._post = np.load(self.post, mmap_mode="r", allow_pickle=False)
            self._pre = np.load(self.pre, mmap_mode="r", allow_pickle=False) if self.pre else self._post
        post = normalize_rgb(self._post[index].copy())
        pre = normalize_rgb(self._pre[index].copy()) if self.pre else post
        pair = torch.stack((pre, post))
        if self.train:
            flips = torch.rand(2) < 0.5
            for axis, flip in zip((-2, -1), flips, strict=True):
                if flip:
                    pair = pair.flip((axis,))
        return pair, self.crops[index].label - 1


def _training_settings(config: Path) -> dict:
    settings = load_config(config)
    model, experiment, training = (settings.get(key) for key in ("model", "experiment", "training"))
    if not all(isinstance(value, dict) for value in (model, experiment, training)):
        raise ConfigError("E1 needs model, experiment and training mappings")
    if (
        model != {"architecture": "siamese_resnet18", "encoder_weights": "imagenet", "num_classes": 4}
        or (experiment.get("id"), experiment.get("evaluate_on")) != ("E1", "validation")
        or experiment.get("input_conditions") != [list(inputs) for inputs in INPUTS.values()]
    ):
        raise ConfigError("E1 requires both shared-encoder input conditions on validation only")
    for key in ("crop_size", "batch_size", "min_visible_side", "epochs", "max_crops_per_class", "subset_seed"):
        if type(training.get(key)) is not int or training[key] < 1:
            raise ConfigError(f"training.{key} must be a positive integer")
    if training["crop_size"] < 64 or training["batch_size"] < 2:
        raise ConfigError("E1 requires crop_size >= 64 and batch_size >= 2")
    if training["subset_seed"] >= 2**32:
        raise ConfigError("training.subset_seed must be a 32-bit seed")
    for key in ("context_padding", "learning_rate"):
        if type(training.get(key)) not in (int, float) or not 0 < training[key] <= 1:
            raise ConfigError(f"training.{key} must be in (0, 1]")
    seeds = training.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ConfigError("training.seeds must contain distinct 32-bit seeds")
    if training.get("amp") not in ("auto", "off"):
        raise ConfigError("training.amp must be auto or off")
    return training


def _subset(crops, cap: int, seed: int):
    groups = {label: [] for label in DAMAGE_CLASS_NAMES}
    for index, crop in enumerate(crops):
        groups[crop.label].append(index)
    random = Random(seed)
    selected = [index for group in groups.values() for index in random.sample(group, min(cap, len(group)))]
    return [crops[index] for index in sorted(selected)]


def _paired_cache(crops, size: int, root: Path, raw: Path, records: dict, manifest: str, name: str) -> tuple[Path, Path]:
    pre_crops = [
        replace(crop, image=raw / records[crop.sample_id]["pre_image_path"],
                sha256=records[crop.sample_id]["sha256"]["pre_image"])
        for crop in crops
    ]
    return (
        cache_damage_crops(pre_crops, size, root, manifest, name + "-pre"),
        cache_damage_crops(crops, size, root, manifest, name + "-post"),
    )


def _crop_fingerprint(crops) -> str:
    rows = [(crop.sample_id, crop.building_index, crop.box, crop.label) for crop in crops]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _initial_weights_sha(model: SiameseDamage) -> str:
    digest = hashlib.sha256()
    for name, weight in model.state_dict().items():
        digest.update(name.encode())
        digest.update(weight.cpu().numpy().tobytes())
    return digest.hexdigest()


def _run_arm(condition: str, seed: int, destination: Path, training: dict, device: torch.device,
             workers: int, crops, caches, class_weights: dict, split_sha: str) -> dict:
    destination.mkdir()
    _, validation = crops
    amp = device.type == "cuda" and training["amp"] == "auto"
    cuda = device.type == "cuda"
    torch.manual_seed(seed)
    # Identical sampler seeds and transformations in each arm for a given seed.
    batches = []
    for partition, items, (pre, post) in zip(("train", "validation"), crops, caches, strict=True):
        is_train = partition == "train"
        dataset = PairedCrops(items, pre if condition == "pre-post" else None, post, train=is_train)
        batches.append(training_loader(dataset, training["batch_size"], workers, cuda, seed if is_train else None))
    train_loader, validation_loader = batches
    model = SiameseDamage(pretrained=True)
    initialization = _initial_weights_sha(model)
    model.to(device)
    weights = torch.tensor(list(class_weights.values()), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    history, best = [], None
    total = training["epochs"]
    for epoch in range(1, total + 1):
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        stats = _train_epoch(model, train_loader, device, amp, optimizer, scaler, weights)
        logits, labels = score_damage(model, validation_loader, device, amp)
        metrics = damage_metrics(labels, logits)
        result = {"epoch": epoch, "training": stats, "validation": metrics}
        if cuda:
            result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        history.append(result)
        rank = metrics["harmonic_f1"], metrics["macro_f1"]
        if best is None or rank > (best["metrics"]["harmonic_f1"], best["metrics"]["macro_f1"]):
            path = destination / "best.pt"
            torch.save({
                "model": {name: weight.cpu() for name, weight in model.state_dict().items()},
                "architecture": "siamese_resnet18", "input_condition": condition,
                "crop_size": training["crop_size"], "crop_policy": {
                    "padding": training["context_padding"], "minimum_side": training["min_visible_side"],
                },
                "classes": list(DAMAGE_CLASS_NAMES.values()), "split_sha256": split_sha,
                "seed": seed, "epoch": epoch, "evaluation_partition": "validation",
            }, path)
            _save_logits(destination / "validation_logits.npz", logits, labels, validation)
            best = {"epoch": epoch, "metrics": metrics, "checkpoint_sha256": sha256(path),
                    "logits_sha256": sha256(destination / "validation_logits.npz")}
        print(f"E1 {seed} {condition} {epoch}/{total}: F1={rank[0]:.4f}, macro={rank[1]:.4f}", flush=True)
    report = {"condition": condition, "seed": seed, "initialization_sha256": initialization,
              "history": history, "best_checkpoint": best}
    write_run_report(destination / "metrics.json", report)
    return report


def compare_temporal(config: Path, data: Path, output: Path, cache: Path, device_name: str, workers: int) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if workers < 0:
        raise ConfigError("workers must be nonnegative")
    training = _training_settings(config)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot initialize a GPU")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    raw, records, split = load_training_sources(data)
    policy = {"padding": training["context_padding"], "minimum_side": training["min_visible_side"]}
    train, _ = read_damage_crops(raw, [records[key] for key in split["partitions"]["train"]], **policy)
    train = _subset(train, training["max_crops_per_class"], training["subset_seed"])
    validation, _ = read_damage_crops(raw, [records[key] for key in split["partitions"]["validation"]], **policy)
    counts = _class_counts(train)
    if not all(counts.values()) or not validation:
        raise ValueError("E1 needs all four training classes and nonempty validation")
    class_weights = {name: min(4.0, math.sqrt(max(counts.values()) / n)) for name, n in counts.items()}
    print(f"E1: {len(train)} train crops, {len(validation)} validation crops; preparing paired cache", flush=True)
    crops = train, validation
    caches = [
        _paired_cache(items, training["crop_size"], cache, raw, records, split["manifest_sha256"], partition)
        for partition, items in zip(("train", "validation"), crops, strict=True)
    ]
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
        "config_sha256": sha256(config), "manifest_sha256": split["manifest_sha256"], "split_sha256": split["split_sha256"],
        "source_sha256": {"training": sha256(Path(__file__)), "model": sha256(Path(temporal_model.__file__))},
        "experiment": "E1", "evaluation_partition": "validation", "architecture": "siamese_resnet18",
        "fusion": "concat(first, second, second - first)", "loss": "weighted_cross_entropy", "optimizer": "AdamW",
        "augmentation": "shared horizontal and vertical flips on train only",
        "checkpoint_selection": "highest harmonic F1, then macro F1, then earliest epoch",
        "training": training, "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "workers": workers,
        "train_crops": len(train), "validation_crops": len(validation),
        "train_crop_sha256": _crop_fingerprint(train), "validation_crop_sha256": _crop_fingerprint(validation),
        "train_classes": counts, "validation_classes": _class_counts(validation), "class_weights": class_weights,
        "input_conditions": INPUTS, "seeds": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".temporal-") as temporary:
        stage = Path(temporary)
        write_run_report(stage / "protocol.json", report)
        started = perf_counter()
        for seed in training["seeds"]:
            arms = {
                condition: _run_arm(condition, seed, stage / f"{seed}-{condition}", training,
                                    device, workers, crops, caches, class_weights, split["split_sha256"])
                for condition in INPUTS
            }
            if arms["pre-post"]["initialization_sha256"] != arms["post-post"]["initialization_sha256"]:
                raise RuntimeError("Paired training arms did not start from identical model weights")
            post, pre = (arms[arm]["best_checkpoint"]["metrics"] for arm in INPUTS)
            report["seeds"].append({
                "seed": seed, "arms": arms,
                "pre_post_minus_post_post": {key: pre[key] - post[key] for key in ("harmonic_f1", "macro_f1")},
            })
        report["duration_seconds"] = perf_counter() - started
        write_run_report(stage / "results.json", report)
        stage.rename(output)
    return report

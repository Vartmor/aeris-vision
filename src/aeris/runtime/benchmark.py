"""Batch-one performance measurement with the G4 checkpoints and review threshold."""

import os
import platform
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torchvision
from PIL import Image

from aeris.calibration.frozen import load_freeze, sha256
from aeris.eval.pipeline import load_evaluation
from aeris.infer.output import _building_record
from aeris.train.common import git_commit, write_run_report


def benchmark_inputs(evaluation) -> list[dict]:
    rows = sorted(
        (evaluation.records[key] for key in evaluation.split["partitions"]["validation"]),
        key=lambda row: (row["building_count"]["post"], row["sample_id"]),
    )
    if len(rows) < 4:
        raise ValueError("Benchmark needs at least four validation images")
    return [rows[(len(rows) - 1) * point // 4] for point in (1, 2, 3, 4)]


def open_benchmark_pairs(evaluation, rows: list[dict], stack: ExitStack) -> list[tuple[Image.Image, Image.Image]]:
    pairs = []
    for row in rows:
        images = []
        for phase in ("pre", "post"):
            path = evaluation.raw / row[f"{phase}_image_path"]
            if sha256(path) != row["sha256"][f"{phase}_image"]:
                raise ValueError(f"Changed benchmark input: {path}")
            image = stack.enter_context(Image.open(path, formats=["PNG"]))
            image.load()
            images.append(image)
        pairs.append((images[0], images[1]))
    return pairs


def benchmark(config: Path, data_config: Path, freeze_path: Path, output: Path, devices: tuple[str, ...]) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    warmup, repeats = 20, 200
    frozen = load_freeze(freeze_path)
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
        "freeze_sha256": frozen.sha256, "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "python": platform.python_version(), "os": platform.platform(), "logical_cpus": os.cpu_count(),
        "warmup": warmup, "measurements": repeats, "image_batch_size": 1, "devices": {},
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        report["cpu"] = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                              if line.startswith("model name")), platform.processor())
    for device in devices:
        evaluation = load_evaluation(config, data_config, device)
        pipeline = evaluation.pipeline
        frozen.check_model(evaluation.identity, pipeline.settings)
        if frozen.record["config_sha256"] != sha256(config):
            raise ValueError("Benchmark configuration differs from the G4 freeze")
        chosen = benchmark_inputs(evaluation)
        report["input"] = [
            {"sample_id": row["sample_id"], "size": [row["width"], row["height"]],
             "labeled_buildings": row["building_count"]["post"], "hashes": {
                 phase: row["sha256"][f"{phase}_image"] for phase in ("pre", "post")
             }}
            for row in chosen
        ]
        with ExitStack() as stack:
            images = open_benchmark_pairs(evaluation, chosen, stack)
            cuda = pipeline.device.type == "cuda"
            timings, candidates = [], []
            print(f"{device}: {warmup} warmups and {repeats} measured predictions", flush=True)
            for index in range(warmup + repeats):
                if cuda:
                    torch.cuda.synchronize(pipeline.device)
                    if index == warmup:
                        torch.cuda.reset_peak_memory_stats(pipeline.device)
                started = perf_counter_ns()
                prediction = pipeline.predict(*images[index % len(images)])
                buildings = [_building_record(item, frozen) for item in prediction.detections]
                if cuda:
                    torch.cuda.synchronize(pipeline.device)
                elapsed = (perf_counter_ns() - started) / 1e6
                if index >= warmup:
                    timings.append(elapsed)
                    candidates.append(len(buildings))
            result = {
                "identity": evaluation.identity, "p50_ms": float(np.percentile(timings, 50)),
                "p95_ms": float(np.percentile(timings, 95)), "times_ms": timings,
                "candidate_counts": candidates, "pytorch_cpu_threads": torch.get_num_threads(),
                "cuda_build": torch.version.cuda if cuda else None,
            }
            if cuda:
                result.update(
                    gpu=torch.cuda.get_device_name(pipeline.device),
                    gpu_total_bytes=torch.cuda.get_device_properties(pipeline.device).total_memory,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(pipeline.device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(pipeline.device),
                )
            report["devices"][device] = result
            print(f"{device}: p50={result['p50_ms']:.2f} ms, p95={result['p95_ms']:.2f} ms", flush=True)
        del pipeline, evaluation
        if cuda:
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_run_report(output, report)
    return report

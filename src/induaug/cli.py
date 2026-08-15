"""Command-line entry points for configuration, gold sets, and a toy demo."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

from .active import ActiveAugmentationLoop
from .config import build_active_components, build_gate_policy, build_ontology, load_config
from .evaluation import GoldSetManifest, TrustedQualityGate
from .generation import ResidualFewShotGenerator
from .types import DefectCondition, FailureRecord, SeedSample


def _toy_samples(seed: int = 3407) -> Tuple[List[SeedSample], List[np.ndarray]]:
    rng = np.random.default_rng(seed)
    condition = DefectCondition(
        product_id="demo-panel",
        part_id="outer_panel",
        material="steel",
        process="stamping",
        defect_type="scratch",
        severity=0.55,
        target_bbox=(0.20, 0.35, 0.78, 0.48),
        lighting="diffuse",
    )
    seeds: List[SeedSample] = []
    normals: List[np.ndarray] = []
    height, width = 96, 96
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    for index in range(5):
        base = 0.48 + 0.05 * np.sin(x_grid / 13.0) + rng.normal(0, 0.012, (height, width))
        normals.append(np.clip(base, 0.0, 1.0).astype(np.float32))
        image = base.copy()
        mask = np.zeros((height, width), dtype=np.float32)
        y = 35 + index * 2
        for x in range(20, 75):
            yy = int(y + 0.08 * (x - 20))
            mask[max(0, yy - 1) : min(height, yy + 2), x] = 1.0
            image[max(0, yy - 1) : min(height, yy + 2), x] -= 0.18 + 0.02 * index
        seeds.append(
            SeedSample(
                image=np.clip(image, 0.0, 1.0).astype(np.float32),
                mask=mask,
                bbox=(20, y - 2, 75, y + 8),
                condition=condition,
                sample_id="real-scratch-%02d" % index,
            )
        )
    return seeds, normals


def command_inspect_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    ontology = build_ontology(config)
    policy = build_gate_policy(config)
    detector, solver, fuse = build_active_components(config)
    output = {
        "project": config.get("project", {}),
        "ontology_version": ontology.version,
        "defect_rules": sorted(ontology.rules),
        "gate": {
            "accept_threshold": policy.accept_threshold,
            "review_threshold": policy.review_threshold,
            "weights": dict(policy.weights),
        },
        "active_loop": {
            "dbscan_eps": detector.dbscan_eps,
            "max_synthetic_ratio": solver.maximum_synthetic_ratio,
            "fuse_drop_points": fuse.drop_threshold_points,
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def command_seal_goldset(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    files = [item for pattern in args.pattern for item in root.glob(pattern) if item.is_file()]
    manifest = GoldSetManifest.create(root, files, metadata={"purpose": "sealed-real-evaluation"})
    manifest.save(args.output)
    print(
        json.dumps(
            {"files": len(files), "manifest": str(args.output), "sha256": manifest.manifest_sha256},
            indent=2,
        )
    )
    return 0


def command_demo(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    seed = int(config.get("project", {}).get("seed", 3407))
    rng = np.random.default_rng(seed)
    seeds, normals = _toy_samples(seed)
    ontology = build_ontology(config)
    gate = TrustedQualityGate(ontology, build_gate_policy(config)).fit(seeds)
    generator = ResidualFewShotGenerator().fit(seeds, normals)
    detector, solver, _ = build_active_components(config)
    detector.fit_reference(seed.condition for seed in seeds)
    failures = []
    for index in range(8):
        feature = np.asarray([index % 2, 0.20 * (index % 3), 0.02 * index, 1.0], dtype=np.float32)
        failures.append(
            FailureRecord(
                failure_id="failure-%02d" % index,
                error_type="false_negative" if index < 6 else "low_confidence",
                feature=feature,
                condition=seeds[0].condition,
                confidence=0.15 + 0.05 * index,
                business_weight=1.0,
            )
        )
    round_result = ActiveAugmentationLoop(detector, solver, generator, gate).run_round(
        failures, args.budget, rng
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for sample in round_result.samples:
        image = Image.fromarray(np.uint8(np.clip(sample.image * 255.0, 0, 255)))
        image.save(args.output / (sample.sample_id + ".png"))
    payload = {
        "blind_spots": [item.__dict__ for item in round_result.blind_spots],
        "plan": [item.__dict__ for item in round_result.plan],
        "routes": dict(Counter(item.route.value for item in round_result.decisions)),
        "decisions": [
            {
                "sample_id": item.sample_id,
                "route": item.route.value,
                "scores": item.scores.as_dict(),
                "reason_codes": item.reason_codes,
            }
            for item in round_result.decisions
        ],
    }
    # DefectCondition values in dataclass dictionaries are not directly JSON serializable.
    for item in payload["blind_spots"]:
        item["representative"] = item["representative"].__dict__
    for item in payload["plan"]:
        item["condition"] = item["condition"].__dict__
    (args.output / "round.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {"output": str(args.output), "routes": payload["routes"]}, ensure_ascii=False, indent=2
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="induaug", description="Industrial data augmentation toolkit"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect-config", help="validate and summarize a YAML configuration"
    )
    inspect_parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    inspect_parser.set_defaults(handler=command_inspect_config)

    gold_parser = subparsers.add_parser("seal-goldset", help="hash and seal a real evaluation set")
    gold_parser.add_argument("--root", type=Path, required=True)
    gold_parser.add_argument("--pattern", action="append", default=["**/*"])
    gold_parser.add_argument("--output", type=Path, required=True)
    gold_parser.set_defaults(handler=command_seal_goldset)

    demo_parser = subparsers.add_parser(
        "demo", help="run a dependency-light synthetic end-to-end demo"
    )
    demo_parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    demo_parser.add_argument("--budget", type=int, default=12)
    demo_parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    demo_parser.set_defaults(handler=command_demo)
    return parser


def main(argv: Sequence[str] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

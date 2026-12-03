"""Train PatchCore on one MVTec AD category with Anomalib, evaluate it and export a verifiable model.

    python -m src.anomaly_detection.train --category bottle

Output (default ``models/anomaly_detection/<category>/``):
    weights/openvino/model.xml|bin   pickle-free model used by the API
    metrics.json                     test-set metrics
    manifest.json                    SHA-256 of every exported file

The script prints the manifest hash; put it in ``configs/config.yaml`` as
``anomaly_detection.manifest_sha256`` so the API refuses any modified model.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from src.security.integrity import write_manifest
from src.utils.config import PROJECT_ROOT, safe_join
from src.utils.logging_setup import configure_logging

logger = logging.getLogger(__name__)

MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)


def _build_evaluator():
    from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score, create_anomalib_metric
    from torchmetrics.classification import BinaryPrecision, BinaryRecall

    Precision = create_anomalib_metric(BinaryPrecision)  # noqa: N806
    Recall = create_anomalib_metric(BinaryRecall)  # noqa: N806
    test_metrics = [
        AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
        F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
        Precision(fields=["pred_label", "gt_label"], prefix="image_"),
        Recall(fields=["pred_label", "gt_label"], prefix="image_"),
        AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
        F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_"),
        AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
    ]
    return Evaluator(test_metrics=test_metrics)


def train(category: str, dataset_root: Path, output_root: Path, allow_download: bool,
          num_workers: int, coreset_ratio: float, also_export_torch: bool) -> None:
    from anomalib.data import MVTecAD
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    if category not in MVTEC_CATEGORIES:
        raise SystemExit(f"unknown category {category!r}; choose one of {', '.join(MVTEC_CATEGORIES)}")

    if not (dataset_root / category).is_dir() and not allow_download:
        raise SystemExit(
            f"Dataset not found at {dataset_root / category}.\n"
            "Download MVTec AD from https://www.mvtec.com/company/research/datasets/mvtec-ad "
            "(licence: CC BY-NC-SA 4.0) and extract it there, or re-run with --allow-download "
            "to let Anomalib download it (it verifies the archive's SHA-256)."
        )

    out_dir = safe_join(output_root, category)
    work_dir = safe_join(output_root, "_runs", category)
    for d in (out_dir / "weights", work_dir):
        if d.exists():
            shutil.rmtree(d)
    out_dir.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(
        root=dataset_root,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=num_workers,
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=coreset_ratio,
        evaluator=_build_evaluator(),
    )
    engine = Engine(default_root_dir=work_dir)

    logger.info("fitting PatchCore on MVTec AD/%s", category)
    engine.fit(datamodule=datamodule, model=model)
    results = engine.test(datamodule=datamodule, model=model)
    metrics = {k: float(v) for k, v in (results[0] if results else {}).items()}
    logger.info("test metrics: %s", json.dumps(metrics, indent=2))

    exported = [engine.export(model=model, export_type=ExportType.OPENVINO, export_root=out_dir)]
    if also_export_torch:
        logger.warning("also exporting a pickle-based Torch model; it is NOT used unless "
                       "allow_pickle_model is enabled")
        exported.append(engine.export(model=model, export_type=ExportType.TORCH, export_root=out_dir))
    logger.info("exported: %s", [str(p) for p in exported])

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    files = [p for p in (out_dir / "weights").rglob("*") if p.is_file()]
    files.append(out_dir / "metrics.json")
    import anomalib

    _, manifest_hash = write_manifest(out_dir, files, extra={
        "category": category,
        "model": "Patchcore(wide_resnet50_2, layer2+layer3)",
        "coreset_sampling_ratio": coreset_ratio,
        "anomalib_version": anomalib.__version__,
        "created_at": datetime.now(UTC).isoformat(),
    })

    # Lightning checkpoints are pickle files and are not needed for inference.
    shutil.rmtree(work_dir, ignore_errors=True)

    rel = out_dir.relative_to(output_root.parent) if out_dir.is_relative_to(output_root.parent) else out_dir
    print("\nModel exported. Add this to configs/config.yaml:\n")
    print("anomaly_detection:")
    print(f"  name: patchcore-mvtec-{category}")
    print(f"  model_dir: {rel.as_posix()}")
    print(f"  manifest_sha256: {manifest_hash}\n")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", default="bottle", choices=MVTEC_CATEGORIES)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "datasets" / "mvtec_ad")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "models" / "anomaly_detection")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--also-export-torch", action="store_true",
                        help="also write a pickle-based .pt (not recommended)")
    args = parser.parse_args()
    if not 0 < args.coreset_ratio <= 1:
        parser.error("--coreset-ratio must be in (0, 1]")
    train(args.category, args.dataset_root.resolve(), args.output_root.resolve(), args.allow_download,
          max(0, args.num_workers), args.coreset_ratio, args.also_export_torch)


if __name__ == "__main__":
    main()

"""Shared training and evaluation used by the command-line scripts."""

from pathlib import Path

from ultralytics import YOLO

from .model import VARIANTS, DFRBTrainer, write_model_config


def train(
    model: str,
    data: str | Path,
    project: str | Path,
    name: str,
    variant: str = "full",
    weights: str = "yolo11m.pt",
    **settings,
) -> Path:
    """Train one detector and return its run directory.

    ``model`` is "dfrb" or an Ultralytics checkpoint such as "yolo11m.pt" for a baseline.
    The pretrained path is always passed explicitly: Ultralytics 8.4.44 skipped the weights of
    ``YOLO("x.pt").train()`` when it was not.
    """
    project = Path(project).resolve()  # a relative project would be placed under Ultralytics' runs_dir
    settings = dict(data=str(data), project=str(project), name=name, **settings)
    if model == "dfrb":
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}, choose from {', '.join(VARIANTS)}")
        detector = YOLO(str(write_model_config(variant, project / "configs")))
        detector.train(trainer=DFRBTrainer, pretrained=weights, **settings)
    else:
        detector = YOLO(model)
        detector.train(pretrained=model, **settings)
    return Path(detector.trainer.save_dir)


def evaluate(weights: str | Path, data: str | Path, **settings) -> dict:
    """Return overall and per-class precision, recall, mAP50 and mAP50-95 on the ``val`` partition.

    Plots are written to an ``eval`` folder next to the weights.
    """
    folder = Path(weights).resolve().parent
    metrics = YOLO(str(weights)).val(data=str(data), project=str(folder), name="eval", exist_ok=True, **settings)
    box = metrics.box
    keys = ("precision", "recall", "mAP50", "mAP50-95")
    return {
        **dict(zip(keys, map(float, box.mean_results()))),
        "per_class": {
            metrics.names[int(c)]: dict(zip(keys, map(float, box.class_result(i))))
            for i, c in enumerate(box.ap_class_index)
        },
    }

"""Build DFRB-YOLO11m model configurations and transfer YOLO11m weights into them."""

from copy import deepcopy
from pathlib import Path

import yaml
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, ROOT

from .block import DFRB

P3_LAYER, P4_LAYER = 16, 19  # neck C3k2 outputs in the Ultralytics YOLO11 definition
P3_CHANNELS, P4_CHANNELS = 256, 512  # YOLO11m widths

# name: (P3 local ratio, P4 local ratio, wide kernel). None means no block at that stage.
VARIANTS = {
    "full": (0.75, 0.50, 9),  # proposed model
    # Table 7: components and placement
    "local-only": (1.0, 1.0, 9),
    "wide-only": (0.0, 0.0, 9),
    "p3-only": (0.75, None, 9),
    "p4-only": (None, 0.50, 9),
    # Table 8: kernel size and channel allocation
    "k5": (0.75, 0.50, 5),
    "k7": (0.75, 0.50, 7),
    "k9-r50-50": (0.50, 0.50, 9),
    "k9-r75-75": (0.75, 0.75, 9),
}


def _insert_after(layers: list, index: int, block: list) -> list:
    """Insert ``block`` after ``index``; later layers that read ``index`` now read the block."""

    def shift(source):
        return source + 1 if source >= index else source

    tail = [[[shift(s) for s in f] if isinstance(f, list) else shift(f), *rest] for f, *rest in layers[index + 1 :]]
    return layers[: index + 1] + [block] + tail


def model_config(variant: str = "full") -> dict:
    """Return an Ultralytics model dictionary for one of ``VARIANTS``."""
    p3, p4, kernel = VARIANTS[variant]
    base = yaml.safe_load((ROOT / "cfg/models/11/yolo11.yaml").read_text(encoding="utf-8"))
    n_backbone = len(base["backbone"])
    layers = deepcopy(base["backbone"] + base["head"])
    if p4 is not None:  # P4 first, so that the P3 index is still valid
        layers = _insert_after(layers, P4_LAYER, [-1, 1, "DFRB", [P4_CHANNELS, p4, kernel]])
    if p3 is not None:
        layers = _insert_after(layers, P3_LAYER, [-1, 1, "DFRB", [P3_CHANNELS, p3, kernel]])
    return {
        "nc": base["nc"],
        "scales": {"m": base["scales"]["m"]},
        "backbone": layers[:n_backbone],
        "head": layers[n_backbone:],
    }


def write_model_config(variant: str, folder: str | Path) -> Path:
    """Write a variant to ``folder``. The "11m" in the name tells Ultralytics which scale to use."""
    path = Path(folder) / f"dfrb-yolo11m-{variant}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(model_config(variant), sort_keys=False), encoding="utf-8")
    return path


def transfer_weights(model, source) -> int:
    """Copy matching weights from ``source`` into ``model`` and return the number of tensors copied.

    Each inserted DFRB moves the later YOLO11m layers down by one, so matching by layer name alone
    would lose the pretrained weights of everything after the first block. This maps the indices.
    A source that already contains DFRB layers is matched by name.
    """
    target = model.state_dict()
    weights = source.float().state_dict()
    blocks = [i for i, layer in enumerate(model.model) if isinstance(layer, DFRB)]
    if any(isinstance(layer, DFRB) for layer in source.model):
        blocks = []
    matched = {}
    for name, value in target.items():
        prefix, index, rest = name.split(".", 2)
        if int(index) in blocks:
            continue
        source_name = f"{prefix}.{int(index) - sum(b < int(index) for b in blocks)}.{rest}"
        if source_name in weights and weights[source_name].shape == value.shape:
            matched[name] = weights[source_name]
    model.load_state_dict(matched, strict=False)
    return len(matched)


class DFRBTrainer(DetectionTrainer):
    """Ultralytics detection trainer that carries YOLO11m weights across the inserted blocks."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
        if weights is not None:
            copied = transfer_weights(model, weights)
            LOGGER.info(f"DFRB: transferred {copied}/{len(model.state_dict())} tensors from pretrained weights")
        return model

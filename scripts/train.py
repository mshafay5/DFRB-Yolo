"""Train DFRB-YOLO11m, one of its ablation variants, or an Ultralytics baseline.

python scripts/train.py --data data/nutritrack/fold1/data.yaml
python scripts/train.py --data data/nutritrack/fold1/data.yaml --variant p3-only --seed 123
python scripts/train.py --data data/nutritrack/fold1/data.yaml --model yolo11m.pt
"""

import argparse
from pathlib import Path

from dfrb_yolo.engine import train
from dfrb_yolo.model import VARIANTS


def add_training_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--epochs", type=int, default=100, help="100 in the paper")
    # The paper does not state the settings below. These are the Ultralytics defaults.
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None, help='for example "0" or "cpu"')
    parser.add_argument("--weights", default="yolo11m.pt", help="pretrained weights for the DFRB models")


def training_settings(args) -> dict:
    return {key: getattr(args, key) for key in ("epochs", "imgsz", "batch", "workers", "device", "weights")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Ultralytics data YAML")
    add_training_arguments(parser)
    parser.add_argument("--model", default="dfrb", help='"dfrb" or a baseline checkpoint such as yolo11m.pt')
    parser.add_argument("--variant", default="full", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    label = f"dfrb-{args.variant}" if args.model == "dfrb" else Path(args.model).stem
    name = args.name or f"{label}-s{args.seed}"
    run = train(
        args.model, args.data, args.project, name, variant=args.variant, seed=args.seed, **training_settings(args)
    )
    print(f"Weights: {run / 'weights'}")


if __name__ == "__main__":
    main()

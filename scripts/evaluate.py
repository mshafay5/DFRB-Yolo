"""Report precision, recall, mAP50 and mAP50-95 on the held-out partition.

python scripts/evaluate.py --weights runs/train/dfrb-full-s42/weights/last.pt --data data/nutritrack/fold1/data.yaml
"""

import argparse
import json
from pathlib import Path

from dfrb_yolo.engine import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, help="also write the result to this JSON file")
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in ("imgsz", "batch", "workers", "device")}
    result = json.dumps(evaluate(args.weights, args.data, **settings), indent=2)
    print(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()

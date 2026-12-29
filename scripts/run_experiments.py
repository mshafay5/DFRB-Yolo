"""Run a grid of trainings and summarise it: cross-validation (Table 9) and ablations (Tables 7 and 8).

python scripts/run_experiments.py --data data/nutritrack/fold{1,2,3,4,5}/data.yaml --models yolo11m.pt full
python scripts/run_experiments.py --data data/nutritrack/fold1/data.yaml --seeds 42 123 2024 \
    --models local-only wide-only p3-only p4-only full

Finished runs are skipped, so an interrupted grid can be restarted. Use another ``--project`` after
changing a setting. ``--data`` takes several files;
write them out in full in PowerShell, which does not expand braces.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from train import add_training_arguments, training_settings

from dfrb_yolo.engine import evaluate, train
from dfrb_yolo.model import VARIANTS

METRICS = ["precision", "recall", "mAP50", "mAP50-95"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_arguments(parser)
    parser.add_argument("--data", nargs="+", required=True, help="one data YAML per split")
    parser.add_argument("--models", nargs="+", required=True, help=f"baseline .pt files or: {', '.join(VARIANTS)}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--project", type=Path, default=Path("runs/experiments"))
    args = parser.parse_args()
    evaluation = {key: getattr(args, key) for key in ("imgsz", "batch", "workers", "device")}

    rows = []
    for data in args.data:
        for model in args.models:
            for seed in args.seeds:
                split = Path(data).resolve().parent.name
                name = f"{split}-{Path(model).stem}-s{seed}"
                result_file = args.project / name / f"result-{args.checkpoint}.json"
                if not result_file.is_file():
                    is_variant = model in VARIANTS
                    run = train(
                        "dfrb" if is_variant else model,
                        data,
                        args.project,
                        name,
                        variant=model if is_variant else "full",
                        seed=seed,
                        exist_ok=True,
                        **training_settings(args),
                    )
                    result = evaluate(run / "weights" / f"{args.checkpoint}.pt", data, **evaluation)
                    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
                result = json.loads(result_file.read_text(encoding="utf-8"))
                rows.append(
                    {"split": split, "model": Path(model).stem, "seed": seed, **{m: result[m] for m in METRICS}}
                )

    table = pd.DataFrame(rows)
    table.to_csv(args.project / "results.csv", index=False)
    # Mean and sample standard deviation over the runs of each model, as in Tables 7 and 9.
    summary = table.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summary.to_csv(args.project / "summary.csv")
    print(table.round(4).to_string(index=False), summary.round(4).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()

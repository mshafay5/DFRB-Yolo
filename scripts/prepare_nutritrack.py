"""Download the public NutriTrack subset, check it, and write plant-disjoint partitions.

python scripts/prepare_nutritrack.py                       # download from Figshare (278 MB)
python scripts/prepare_nutritrack.py --zip path/to/archive.zip
"""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from dfrb_yolo.data import PAPER_TEST_PLANTS, plant_folds, read_manifest, read_names, write_partition

ARTICLE = "https://api.figshare.com/v2/articles/35487442/versions/{version}"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def get_archive(folder: Path, version: int, local: Path | None) -> Path:
    """Return a verified copy of the archive, downloading it only when needed."""
    with urllib.request.urlopen(ARTICLE.format(version=version), timeout=60) as response:
        files = json.load(response)["files"]
    if len(files) != 1:
        raise SystemExit(
            f"Expected one file in version {version}, found {len(files)}. Download it by hand and use --zip."
        )
    info = files[0]
    path = local or folder / info["name"]
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {info['name']} ({info['size'] / 1e6:.0f} MB)")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(info["download_url"], partial)
        partial.replace(path)
    if md5(path) != info["computed_md5"]:
        raise SystemExit(f"{path} does not match the Figshare checksum. Delete it and try again.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/nutritrack"))
    parser.add_argument("--zip", type=Path, help="use an archive you already downloaded")
    parser.add_argument("--version", type=int, default=2, help="Figshare version of the dataset")
    parser.add_argument("--test-plants", nargs="+", help="default: the paper's test plants present in the data")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="seed for assigning plants to folds 2 and up")
    args = parser.parse_args()

    archive = get_archive(args.out, args.version, args.zip)
    raw = args.out / "raw"
    with zipfile.ZipFile(archive) as file:
        file.extractall(raw)

    table, names = read_manifest(raw), read_names(raw)
    plants = sorted(table["plant_id"].unique())
    test = args.test_plants or [p for p in PAPER_TEST_PLANTS if p in plants]
    folds = plant_folds(plants, args.folds, args.seed, first_fold=test)
    print(f"{len(table)} canopy images, {len(plants)} plants, rounds {sorted(table['round'].unique().tolist())}")
    for i, fold in enumerate(folds, 1):
        path = write_partition(table, fold, names, args.out / f"fold{i}")
        print(f"fold {i}: {len(fold)} test plants ({', '.join(fold)}) -> {path}")


if __name__ == "__main__":
    main()

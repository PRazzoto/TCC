from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


DATASET_HANDLE = "shuokanghuang/wimans/versions/1"
SOURCE_PREFIX = "wifi_csi/mat"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_one(label: str, subset_dir: Path, force: bool) -> Path:
    import kagglehub

    relative = f"{SOURCE_PREFIX}/{label}.mat"
    target = subset_dir / relative
    if target.exists() and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if force and target.exists():
        target.unlink()
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            resolved = Path(
                kagglehub.dataset_download(
                    DATASET_HANDLE,
                    path=relative,
                    output_dir=str(subset_dir),
                    force_download=force,
                )
            )
            if resolved.exists():
                return resolved
        except Exception as error:
            last_error = error
        time.sleep(min(30, 2 ** (attempt + 1)))
    raise RuntimeError(f"download failed for {label}: {last_error}")


def download_raw_subset(
    subset_dir: Path,
    selection_csv: Path,
    workers: int = 4,
    force: bool = False,
) -> dict[str, Path]:
    selection = pd.read_csv(selection_csv)
    labels = selection["label"].astype(str).tolist()
    paths: dict[str, Path] = {}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download_one, label, subset_dir, force
            ): label
            for label in labels
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            label = futures[future]
            try:
                paths[label] = future.result()
            except Exception as error:
                failures.append(f"{label}: {error}")
            if completed % 25 == 0 or completed == len(futures):
                print(f"Resolved raw MAT {completed}/{len(futures)}", flush=True)
    if failures:
        raise RuntimeError("Raw MAT download failures:\n" + "\n".join(failures))
    rows = [
        {
            "label": label,
            "relative_path": paths[label].relative_to(subset_dir).as_posix(),
            "bytes": paths[label].stat().st_size,
            "sha256": _sha256(paths[label]),
        }
        for label in labels
    ]
    csv_path = subset_dir / "raw_csi_manifest.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
    json_path = subset_dir / "raw_csi_manifest.json"
    json_path.write_text(
        json.dumps(
            {
                "dataset": DATASET_HANDLE,
                "source_prefix": SOURCE_PREFIX,
                "recordings": len(rows),
                "total_bytes": sum(row["bytes"] for row in rows),
                "selection_csv": str(selection_csv),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"csv": csv_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download raw complex WiMANS MAT files for a frozen subset."
    )
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    selection = args.selection_csv or args.subset_dir / "benchmark_selection.csv"
    outputs = download_raw_subset(
        args.subset_dir, selection, args.workers, args.force
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

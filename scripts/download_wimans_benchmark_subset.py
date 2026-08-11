from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import numpy as np


DATASET_HANDLE = "shuokanghuang/wimans/versions/1"
SOURCE_PREFIX = "wifi_csi/amp"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_homogeneous_samples(
    annotation_csv: Path, user_counts: tuple[int, ...] = (3,)
) -> pd.DataFrame:
    """Select same-activity multi-user samples for the requested user counts."""
    frame = pd.read_csv(annotation_csv)
    frame["group"] = frame["label"].str.extract(r"act_(\d+)_")[0].astype(int)
    frame["sample_index"] = frame["label"].str.extract(r"act_\d+_(\d+)")[0].astype(int)
    activity_columns = [f"user_{index}_activity" for index in range(1, 7)]

    selected = frame.loc[frame["number_of_users"].isin(user_counts)].copy()
    selected["activities"] = selected[activity_columns].apply(
        lambda row: tuple(str(value) for value in row.dropna()), axis=1
    )
    homogeneous = selected["activities"].map(lambda values: len(set(values)) == 1)
    selected = selected.loc[homogeneous].copy()
    selected["activity"] = selected["activities"].str[0]
    selected["location_repetition"] = selected.groupby(
        ["group", "activity"], sort=False
    ).cumcount()
    columns = [
        "label", "group", "sample_index", "environment", "wifi_band",
        "number_of_users", "activity", "location_repetition",
    ]
    selected = selected[columns].sort_values(["group", "sample_index"]).reset_index(drop=True)

    expected_by_users = {2: 594, 3: 378, 4: 216, 5: 162}
    unknown = sorted(set(user_counts) - set(expected_by_users))
    if unknown:
        raise ValueError(f"Unsupported homogeneous benchmark user counts: {unknown}")
    expected_groups = 18 * len(user_counts)
    expected_total = sum(expected_by_users[count] for count in user_counts)
    expected_activities = 9
    if selected["group"].nunique() != expected_groups:
        raise ValueError(f"Expected {expected_groups} groups; found {selected['group'].nunique()}")
    if len(selected) != expected_total:
        raise ValueError(f"Expected {expected_total} samples; found {len(selected)}")
    expected_group_counts = {
        2: [9, 36, 54] * 6,
        3: [9, 18, 36] * 6,
        4: [9, 9, 18] * 6,
        5: [9, 9, 9] * 6,
    }
    counts = sorted(selected.groupby("group").size().tolist())
    expected_counts = sorted(
        count for users in user_counts for count in expected_group_counts[users]
    )
    if counts != expected_counts:
        raise ValueError(f"Unexpected per-group sample counts: {counts}")
    if selected["activity"].nunique() != expected_activities:
        raise ValueError(
            f"Expected {expected_activities} activities; found {selected['activity'].nunique()}"
        )
    return selected


def select_homogeneous_three_user_samples(annotation_csv: Path) -> pd.DataFrame:
    """Backward-compatible name for the original three-user benchmark."""
    return select_homogeneous_samples(annotation_csv, (3,))


def _download_one(label: str, output_dir: Path, force: bool) -> Path:
    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "Install the optional downloader with `python -m pip install kagglehub`."
        ) from error

    relative = f"{SOURCE_PREFIX}/{label}.npy"
    target = output_dir / relative
    if target.exists() and not force:
        try:
            array = np.load(target, allow_pickle=False, mmap_mode="r")
            if array.ndim == 4 and array.shape[1:] == (3, 3, 30) and len(array) >= 256:
                return target
        except Exception:
            pass
        target.unlink()
    last_error: Exception | None = None
    resolved: str | None = None
    for attempt in range(6):
        try:
            resolved = kagglehub.dataset_download(
                DATASET_HANDLE,
                path=relative,
                output_dir=str(output_dir),
                force_download=force,
            )
            break
        except Exception as error:
            last_error = error
            if attempt == 5:
                break
            time.sleep(min(30, 2 ** (attempt + 1)))
    if resolved is None:
        raise RuntimeError(f"Kaggle download failed after retries: {last_error}")
    path = Path(resolved)
    if not path.exists():
        raise FileNotFoundError(f"Kaggle reported a missing download: {path}")
    return path


def download_subset(
    annotation_csv: Path,
    output_dir: Path,
    workers: int = 6,
    force: bool = False,
    user_counts: tuple[int, ...] = (3,),
) -> dict[str, Path]:
    selection = select_homogeneous_samples(annotation_csv, user_counts)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_download_one, label, output_dir, force): label
            for label in selection["label"]
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            label = futures[future]
            try:
                paths[label] = future.result()
            except Exception as error:  # report all failures after parallel work finishes
                failures.append(f"{label}: {error}")
            if completed % 25 == 0 or completed == len(futures):
                print(f"Resolved {completed}/{len(futures)} files")
    if failures:
        raise RuntimeError("Download failures:\n" + "\n".join(failures))

    manifest = selection.copy()
    manifest["relative_path"] = manifest["label"].map(
        lambda label: paths[label].relative_to(output_dir).as_posix()
    )
    manifest["bytes"] = manifest["label"].map(lambda label: paths[label].stat().st_size)
    manifest["sha256"] = manifest["label"].map(lambda label: _sha256(paths[label]))
    csv_path = output_dir / "benchmark_selection.csv"
    manifest.to_csv(csv_path, index=False, lineterminator="\n")
    json_path = output_dir / "benchmark_manifest.json"
    payload = {
        "dataset": DATASET_HANDLE,
        "selection_rule": (
            f"all WiMANS records with number_of_users in {list(user_counts)} whose annotated "
            "activities are identical; annotations define the evaluation population but are not model inputs"
        ),
        "labels_used_during_model_fitting": False,
        "recordings": len(manifest),
        "groups": int(manifest["group"].nunique()),
        "environments": sorted(manifest["environment"].unique().tolist()),
        "wifi_bands": sorted(float(value) for value in manifest["wifi_band"].unique()),
        "activities": sorted(manifest["activity"].unique().tolist()),
        "user_counts": sorted(int(value) for value in manifest["number_of_users"].unique()),
        "total_bytes": int(manifest["bytes"].sum()),
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"selection": csv_path, "manifest": json_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a frozen homogeneous-activity WiMANS benchmark subset."
    )
    parser.add_argument("--annotation", type=Path, default=Path("data/annotation.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/wimans_subset"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--users", type=int, nargs="+", default=[3])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    generated = download_subset(
        arguments.annotation, arguments.output_dir, arguments.workers, arguments.force,
        tuple(sorted(set(arguments.users))),
    )
    for name, path in generated.items():
        print(f"{name}: {path}")

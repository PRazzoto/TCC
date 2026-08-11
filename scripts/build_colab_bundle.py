from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".matplotlib-cache",
    ".mplconfig",
    "colab_bundle",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
STORED_SUFFIXES = {
    ".npz",
    ".zip",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".gz",
    ".7z",
}


def _source_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRECTORIES for part in relative.parts):
            continue
        if not path.is_file() or path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_bundle(output: Path) -> dict[str, object]:
    files = _source_files()
    source_bytes = sum(path.stat().st_size for path in files)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    started = time.monotonic()
    content_manifest = {
        "bundle": "WiMANS complete Colab reproduction package",
        "root": "End2End",
        "source_files": len(files),
        "source_bytes": source_bytes,
        "excluded_directories": sorted(EXCLUDED_DIRECTORIES),
        "excluded_suffixes": sorted(EXCLUDED_SUFFIXES),
        "contains_raw_csi": True,
        "contains_precomputed_features": True,
        "contains_frozen_models_and_results": True,
        "launcher": "End2End/notebooks/ABRIR_E_RODAR_WIMANS_COLAB.ipynb",
    }
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as archive:
        archive.writestr(
            "End2End/BUNDLE-CONTENTS.json",
            json.dumps(content_manifest, indent=2, sort_keys=True) + "\n",
        )
        completed_bytes = 0
        for index, path in enumerate(files, start=1):
            relative = path.relative_to(ROOT).as_posix()
            suffix = path.suffix.lower()
            if suffix in STORED_SUFFIXES:
                archive.write(
                    path,
                    f"End2End/{relative}",
                    compress_type=zipfile.ZIP_STORED,
                )
            else:
                archive.write(
                    path,
                    f"End2End/{relative}",
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=1,
                )
            completed_bytes += path.stat().st_size
            if index % 100 == 0 or index == len(files):
                print(
                    f"Packed {index}/{len(files)} files "
                    f"({100 * completed_bytes / source_bytes:.1f}% source bytes)",
                    flush=True,
                )
    result = {
        **content_manifest,
        "archive": output.name,
        "archive_bytes": output.stat().st_size,
        "archive_sha256": _sha256(output),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the complete WiMANS Google Colab bundle."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "colab_bundle" / "WIMANS_COLAB_COMPLETO.zip",
    )
    args = parser.parse_args()
    result = build_bundle(args.output.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Verify the shared model/result snapshot without loading PyTorch or image data."""

import argparse
import hashlib
import json
from pathlib import Path


def verify_artifacts(root: Path) -> int:
    root = Path(root).resolve()
    inventory = json.loads((root / "artifacts.json").read_text(encoding="utf-8"))
    failures = []
    for entry in inventory["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Artifact path escapes the repository: {entry['path']}")
        if not path.is_file():
            failures.append(f"Missing: {entry['path']}")
            continue
        if path.stat().st_size != entry["size_bytes"]:
            failures.append(f"Size mismatch: {entry['path']}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            failures.append(f"SHA256 mismatch: {entry['path']}")
    if failures:
        raise ValueError("Shared artifact verification failed:\n" + "\n".join(failures))
    return len(inventory["files"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        count = verify_artifacts(args.root)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {count} shared artifact files (sizes and SHA256).")


if __name__ == "__main__":
    main()

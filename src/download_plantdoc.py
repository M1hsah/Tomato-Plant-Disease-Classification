"""Download only tomato images from PlantDoc, with portable filenames.

Windows cannot check out some original filenames containing '?'. Extracting
selected files from the official archive avoids that Git checkout failure.

Usage: python -m src.download_plantdoc [--out data/raw/plantdoc] [--ref COMMIT]
"""

import argparse
import shutil
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

from src.data_paths import portable_filename


def extract_tomato_images(archive: Path, destination: Path) -> int:
    """Extract train/test tomato images, detecting filename collisions first."""
    destination = Path(destination).resolve()
    with ZipFile(archive) as zipped:
        selected = {}
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename).parts
            if (member.is_dir() or len(parts) != 4 or parts[1] not in {"train", "test"}
                    or not parts[2].startswith("Tomato")
                    or PurePosixPath(parts[3]).suffix.lower() not in {".jpg", ".jpeg", ".png"}):
                continue
            target = destination.joinpath(*(portable_filename(part) for part in parts[1:])).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive path escapes destination: {member.filename}")
            if target in selected:
                raise ValueError(f"Portable filename collision: {member.filename}")
            selected[target] = member
        if not selected:
            raise ValueError("No PlantDoc tomato images found in archive")
        for target, member in selected.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            contents = zipped.read(member)
            if target.exists():
                if target.read_bytes() != contents:
                    raise ValueError(f"Existing image differs; not overwriting: {target}")
            else:
                target.write_bytes(contents)
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/plantdoc"))
    parser.add_argument("--ref", default="master", help="upstream Git commit or branch")
    parser.add_argument("--archive", type=Path, help="use an existing ZIP, without downloading")
    args = parser.parse_args()
    archive = args.archive
    if archive is None:
        cache = args.out.parent / ".downloads"
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / f"plantdoc-{quote(args.ref, safe='')}.zip"
        if not archive.exists():
            url = f"https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/{quote(args.ref, safe='')}"
            print(f"Downloading {url}", flush=True)
            partial = archive.with_suffix(".zip.part")
            with urlopen(url, timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            partial.replace(archive)
    count = extract_tomato_images(archive, args.out)
    print(f"Ready: {count} tomato images in {args.out}")


if __name__ == "__main__":
    main()

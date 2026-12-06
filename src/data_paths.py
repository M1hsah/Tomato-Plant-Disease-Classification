"""Resolve original dataset names on filesystems that cannot store '?' characters."""

from pathlib import Path, PurePosixPath


def portable_filename(name: str) -> str:
    """Encode Windows-invalid filename characters, preserving other characters."""
    return "".join(f"%{ord(char):02X}" if char in '<>:"\\|?*' else char for char in name)


def resolve_image_path(data_dir, relative_path: str) -> Path:
    """Prefer the original name, otherwise use its portable alias.

    This lets Windows use a byte-identical copy of the team's original manifest;
    only filenames on disk change, never labels, groups or split assignments.
    """
    original = Path(data_dir) / relative_path
    portable = Path(data_dir).joinpath(*(portable_filename(part) for part in PurePosixPath(relative_path).parts))
    if original == portable or original.is_file():
        return original
    return portable

"""Resolve original dataset names on Windows-compatible filesystems."""

from pathlib import Path, PurePosixPath


def portable_filename(name: str) -> str:
    """Encode Windows-invalid filename characters, preserving other characters."""
    return "".join(
        f"%{ord(char):02X}" if char in '<>:"\\|?*' else char
        for char in name
    )


def resolve_image_path(data_dir, relative_path: str) -> Path:
    """Support original filenames, percent-encoded aliases and underscore aliases."""

    original = Path(data_dir) / relative_path

    portable = Path(data_dir).joinpath(
        *(portable_filename(part)
          for part in PurePosixPath(relative_path).parts)
    )

    if original == portable or original.is_file():
        return original

    if portable.is_file():
        return portable

    # Support locally downloaded files with '?' replaced by '_'
    underscore = Path(data_dir) / relative_path.replace("?", "_")

    if underscore.is_file():
        return underscore

    return portable
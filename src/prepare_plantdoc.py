"""Derive a PlantDoc adaptation manifest without changing the original split.

Keep the deduplicated official test subset; stratify the original training pool
into training and validation. PlantVillage and excluded rows remain unchanged.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.prepare import LABELS, NUM_CLASSES


def validate_plantdoc_splits(manifest: pd.DataFrame) -> None:
    """Reject incomplete splits, relabeling, excluded images and test leakage."""
    required = {"path", "source", "label", "label_idx", "orig_split", "group_id",
                "phash", "is_duplicate", "split"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(required - set(manifest.columns))}")
    pd_rows = manifest[manifest["source"] == "plantdoc"]
    if pd_rows.empty or pd_rows[list(required)].isna().any().any():
        raise ValueError("PlantDoc manifest rows must have complete metadata")
    if not pd_rows["is_duplicate"].isin([True, False]).all():
        raise ValueError("is_duplicate must contain boolean values")
    excluded = pd_rows["is_duplicate"]
    if not pd_rows.loc[excluded, "split"].eq("excluded").all():
        raise ValueError("Excluded PlantDoc images cannot enter training, validation or testing")
    kept = pd_rows.loc[~excluded]
    if not kept["split"].isin(["train", "val", "test"]).all():
        raise ValueError("PlantDoc adaptation requires a derived train/val/test manifest")
    if not kept["orig_split"].isin(["train", "test"]).all():
        raise ValueError("Unknown original PlantDoc split")
    if not kept["orig_split"].eq("test").equals(kept["split"].eq("test")):
        raise ValueError("The official PlantDoc test subset must remain test-only and unchanged")
    expected_labels = kept["label_idx"].map(dict(enumerate(LABELS)))
    if not expected_labels.eq(kept["label"]).all():
        raise ValueError("PlantDoc label indices differ from the shared class order")
    if kept["path"].duplicated().any():
        raise ValueError("PlantDoc manifest contains duplicate image paths")
    for key in ["path", "group_id", "phash"]:
        if kept.groupby(key)["split"].nunique().gt(1).any():
            raise ValueError(f"PlantDoc {key} overlap between training, validation and test")
    for split in ["train", "val", "test"]:
        if set(kept.loc[kept["split"] == split, "label_idx"]) != set(range(NUM_CLASSES)):
            raise ValueError(f"PlantDoc {split} must contain all {NUM_CLASSES} classes")


def build_plantdoc_manifest(original: pd.DataFrame, seed: int = 42,
                           val_fraction: float = 0.2) -> pd.DataFrame:
    """Preserve all metadata; change only kept PlantDoc rows' split values."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    result = original.copy()
    pd_rows = result[result["source"] == "plantdoc"]
    if not pd_rows["is_duplicate"].isin([True, False]).all():
        raise ValueError("is_duplicate must contain boolean values")
    kept = pd_rows[~pd_rows["is_duplicate"]]
    if not kept["split"].eq("field_test").all():
        raise ValueError("Use the original field-test manifest, not an already adapted manifest")
    # Deduplication retains one image per group. Refuse to split a changed dataset
    # by individual images if that invariant no longer holds.
    if kept["group_id"].duplicated().any() or kept["phash"].duplicated().any():
        raise ValueError("Deduplicate PlantDoc before deriving the adaptation split")
    if not kept["orig_split"].isin(["train", "test"]).all():
        raise ValueError("Unknown original PlantDoc split")
    pool = kept[kept["orig_split"] == "train"].sort_values("path")
    train, val = train_test_split(pool, test_size=val_fraction, random_state=seed,
                                 stratify=pool["label_idx"])
    result.loc[kept.index, "split"] = "test"
    result.loc[train.index, "split"] = "train"
    result.loc[val.index, "split"] = "val"
    validate_plantdoc_splits(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/manifest_plantdoc.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if args.manifest.resolve() == args.out.resolve():
        parser.error("The derived manifest must not overwrite the original manifest")
    original = pd.read_csv(args.manifest, dtype={"phash": str})
    derived = build_plantdoc_manifest(original, args.seed, args.val_fraction)
    if args.out.exists():
        existing = pd.read_csv(args.out, dtype={"phash": str})
        if not existing.equals(derived):
            parser.error("Existing derived manifest differs; choose a new output path")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        derived.to_csv(args.out, index=False)
    kept = derived[(derived["source"] == "plantdoc") & ~derived["is_duplicate"]]
    print(pd.crosstab(kept["label"], kept["split"]).reindex(LABELS).to_string())
    print(f"Wrote {args.out}: {kept['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()

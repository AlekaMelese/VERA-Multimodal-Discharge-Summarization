"""
05_multimodal_dataset.py — Step 5 of v2 (multimodal) implementation.

Model-AGNOSTIC PyTorch Dataset.  Returns raw fields per record:
  • subject_id, study_id, note_id  (provenance)
  • input_note     (str)           — cleaned discharge note
  • image          (PIL.Image)     — lazy-loaded 512×512 cached JPG
  • report         (str)           — cleaned radiology report
  • target         (str)           — cleaned BHC narrative

No tokenization, no image transform, no normalisation.  Those are model-specific
and happen in a per-model collator (step 6+).

Quick smoke-test (no torch required to instantiate; needs torch only for DataLoader):
  python3 05_multimodal_dataset.py            # checks train+val+test sizes
  python3 05_multimodal_dataset.py --show 3   # prints first 3 records

Programmatic use:
  from multimodal_dataset import MultimodalDataset
  ds = MultimodalDataset("train")
  print(len(ds), ds[0]["subject_id"])
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:
    sys.exit("ERROR: Pillow not installed. Run: pip install Pillow")

# torch is optional for instantiation — only DataLoader uses it
try:
    from torch.utils.data import Dataset
    _TORCH_AVAILABLE = True
except ImportError:
    Dataset = object  # type: ignore
    _TORCH_AVAILABLE = False


# -------- paths --------
HERE     = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


_IMAGE_DIR = DATA_DIR / "preprocessed" / "images"


def _split_file(split: str) -> Path:
    for suffix in (f"multimodal_{split}_clean.jsonl",
                   f"multimodal_{split}_cleaned.jsonl",
                   f"multimodal_{split}_preprocessed.jsonl",
                   f"multimodal_{split}.jsonl"):
        p = DATA_DIR / suffix
        if p.exists():
            return p
    return DATA_DIR / f"multimodal_{split}_preprocessed.jsonl"


def _remap_image_path(stored: str) -> Path:
    """Remap earlier-cluster absolute paths to the preprocessed images dir."""
    stem = Path(stored).stem
    local = _IMAGE_DIR / f"{stem}.jpg"
    if local.exists():
        return local
    return Path(stored)


# ============================================================ Dataset
class MultimodalDataset(Dataset):
    """Lazy-loading multimodal dataset.

    Args
    ----
    split           : one of {"train", "val", "test"}
    transform_image : optional callable applied to the PIL.Image before return.
                      Leave None to get the raw PIL.Image for per-model processors.
    keep_in_memory  : if True, holds all records in memory.  44K records ≈ 250 MB,
                      so memory is fine; images are still lazy.
    """

    def __init__(self,
                 split: str,
                 transform_image=None,
                 keep_in_memory: bool = True) -> None:
        path = _split_file(split)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run 04_preprocess.py first."
            )
        self.split = split
        self.path  = path
        self.transform_image = transform_image
        self.keep_in_memory  = keep_in_memory
        if keep_in_memory:
            self._records: list[dict] = [json.loads(line)
                                         for line in path.open()]
        else:
            # Build a byte-offset index for random access without RAM
            self._offsets: list[int] = []
            with path.open("rb") as f:
                pos = 0
                for line in f:
                    self._offsets.append(pos)
                    pos += len(line)

    def __len__(self) -> int:
        return (len(self._records)
                if self.keep_in_memory
                else len(self._offsets))

    def _read_record(self, idx: int) -> dict:
        if self.keep_in_memory:
            return self._records[idx]
        with self.path.open("rb") as f:
            f.seek(self._offsets[idx])
            return json.loads(f.readline().decode("utf-8"))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self._read_record(idx)
        img_path = _remap_image_path(r["cxr_image_path"])
        img = Image.open(img_path).convert("RGB")
        if self.transform_image is not None:
            img = self.transform_image(img)
        return {
            "subject_id": r["subject_id"],
            "study_id":   r["study_id"],
            "dicom_id":   Path(r["cxr_image_path"]).stem,
            "note_id":    r["note_id"],
            "input_note": r["input_note"],
            "image":      img,
            "cxr_image_path": str(img_path),
            "report":     r["radiology_report"],
            "target":     r["target_bhc"],
        }


# ============================================================ smoke test
def _show(n: int) -> None:
    """Print the first n records from each split (sanity check)."""
    for split in ("train", "val", "test"):
        ds = MultimodalDataset(split)
        print(f"\n=== {split}  (n = {len(ds):,}) ===")
        for i in range(min(n, len(ds))):
            s = ds[i]
            print(f"  [{i}] subject={s['subject_id']}  study={s['study_id']}")
            print(f"      image: {s['image'].size}  mode={s['image'].mode}")
            print(f"      note ({len(s['input_note'])} ch): "
                  f"{s['input_note'][:120]}...")
            print(f"      tgt  ({len(s['target'])} ch): "
                  f"{s['target'][:120]}...")
            print(f"      rpt  ({len(s['report'])} ch): "
                  f"{s['report'][:120]}...")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0,
                    help="Print first N records from each split.")
    args = ap.parse_args()

    # Always print sizes
    sizes = {}
    for split in ("train", "val", "test"):
        ds = MultimodalDataset(split)
        sizes[split] = len(ds)
        # touch first record to confirm image loads
        _ = ds[0]
    print(f"train: {sizes['train']:,}  val: {sizes['val']:,}  "
          f"test: {sizes['test']:,}  "
          f"(total: {sum(sizes.values()):,})")

    if args.show:
        _show(args.show)

    if _TORCH_AVAILABLE:
        from torch.utils.data import DataLoader
        ds = MultimodalDataset("val")
        # default collate would fail on PIL.Image; provide a passthrough collate
        dl = DataLoader(ds, batch_size=2, shuffle=False,
                        collate_fn=lambda batch: batch)
        b = next(iter(dl))
        print(f"\nDataLoader smoke-test: batch size = {len(b)}, "
              f"first subject_id = {b[0]['subject_id']}")
    else:
        print("\n(torch not installed — DataLoader smoke-test skipped)")

    print("\n✅ Step 5 dataset class verified.  Ready for per-model collator (step 6).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

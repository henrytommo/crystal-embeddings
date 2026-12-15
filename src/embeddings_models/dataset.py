"""Build the frozen dataset: JARVIS dft_3d -> DSL string, properties, split.

    PYTHONPATH=src python -m embeddings_models.dataset --version v1

A dataset is built once and never overwritten: a new filter means a new
version (v2, ...), so every run can be traced back to the exact data it used.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from crystal_dsl import encode
from jarvis.core.atoms import Atoms
from jarvis.db.figshare import data as jarvis_data
from pymatgen.core import Composition

from embeddings_models.paths import DATASET_DIR, JARVIS_DIR

PROPERTIES = {  # our column name -> JARVIS key
    "bandgap_optb88vdw": "optb88vdw_bandgap",
    "bandgap_mbj": "mbj_bandgap",
    "e_form": "formation_energy_peratom",
}


def _number(value):
    """JARVIS marks missing values as "na"."""
    return None if value == "na" else float(value)


def load_jarvis(jarvis_dir=JARVIS_DIR, max_atoms=8, max_ehull=0.1):
    """Yield small, near-stable JARVIS entries as dicts with a pymatgen structure.

    The dataset is downloaded into jarvis_dir on first use.
    """
    jarvis_dir.mkdir(parents=True, exist_ok=True)
    for entry in jarvis_data("dft_3d", store_dir=str(jarvis_dir)):
        ehull = _number(entry.get("ehull", "na"))
        if ehull is None or ehull > max_ehull:
            continue
        if len(entry["atoms"]["elements"]) > max_atoms:
            continue
        row = {"jid": entry["jid"], "formula": entry["formula"]}
        row.update({col: _number(entry.get(key, "na")) for col, key in PROPERTIES.items()})
        row["structure"] = Atoms.from_dict(entry["atoms"]).pymatgen_converter()
        yield row


def composition_split(formula):
    """train / val / test (80/10/10) from a hash of the reduced formula.

    Polymorphs share a formula, so they always land in the same split and the
    test set never contains a different structure of a training compound.
    The hash is fixed, so the split never changes between builds.
    """
    reduced = Composition(formula).reduced_formula
    bucket = int(hashlib.md5(reduced.encode()).hexdigest(), 16) % 10
    return "test" if bucket == 9 else "val" if bucket == 8 else "train"


def build(version, jarvis_dir=JARVIS_DIR, out_dir=DATASET_DIR, limit=None):
    """Encode every filtered crystal and write <version>.csv plus a summary."""
    out_path = out_dir / f"{version}.csv"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists: datasets are frozen, use a new version")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, failures = [], []
    for i, row in enumerate(load_jarvis(jarvis_dir)):
        if limit is not None and i >= limit:
            break
        structure = row.pop("structure")
        try:
            row["dsl"] = encode(structure)
        except Exception as err:  # keep going: one odd crystal shouldn't stop the build
            failures.append({"jid": row["jid"], "error": repr(err)})
            continue
        row["split"] = composition_split(row["formula"])
        rows.append(row)
        if len(rows) % 1000 == 0:
            print(f"encoded {len(rows)}")

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    pd.DataFrame(failures, columns=["jid", "error"]).to_csv(
        out_dir / f"{version}_failures.csv", index=False
    )

    elements = Counter(el.symbol for f in df["formula"] for el in Composition(f))
    summary = {
        "n_crystals": len(df),
        "n_failed": len(failures),
        "n_per_split": df["split"].value_counts().to_dict(),
        "n_with_value": {col: int(df[col].notna().sum()) for col in PROPERTIES},
        "n_metals_optb88vdw": int((df["bandgap_optb88vdw"] == 0).sum()),
        "crystals_per_element": dict(elements.most_common()),
    }
    (out_dir / f"{version}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "crystals_per_element"}, indent=2))
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--jarvis-dir", type=Path, default=JARVIS_DIR,
                        help="folder holding (or to download) the JARVIS zip")
    parser.add_argument("--limit", type=int, help="only the first N crystals (for a quick try)")
    args = parser.parse_args()
    build(args.version, jarvis_dir=args.jarvis_dir, limit=args.limit)


if __name__ == "__main__":
    main()

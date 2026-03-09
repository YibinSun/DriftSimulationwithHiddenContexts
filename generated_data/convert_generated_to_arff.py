from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

INPUTS = [
    ("ElecNormNew_chatterjee.csv", "real_data/ElecNormNew.arff"),
    ("WISDM_shapley.csv", "real_data/WISDM.arff"),
    ("superconductivity_shapley.csv", "real_data/superconductivity.arff"),
    ("superconductivity_chatterjee.csv", "real_data/superconductivity.arff"),
]
OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_arff_attributes(arff_path: Path) -> dict[str, str]:
    attr_types: dict[str, str] = {}
    for line in arff_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if not s.lower().startswith("@attribute"):
            continue

        m = re.match(r"@attribute\s+('([^']+)'|\"([^\"]+)\"|(\S+))\s+(.+)$", s, flags=re.IGNORECASE)
        if not m:
            continue
        name = m.group(2) or m.group(3) or m.group(4)
        typ = m.group(5).strip()
        attr_types[name] = typ
    return attr_types


def arff_safe_name(name: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        return name
    return "'" + name.replace("'", "\\'") + "'"


def infer_arff_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    uniques = sorted(series.dropna().astype(str).unique().tolist())
    esc = [u.replace("\\", "\\\\").replace("'", "\\'") for u in uniques]
    return "{" + ",".join(f"'{u}'" for u in esc) + "}"


def value_to_arff(v) -> str:
    if pd.isna(v):
        return "?"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{s}'"


def convert_one(csv_path: Path, ref_arff: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    ref_types = parse_arff_attributes(ref_arff)

    header = [
        f"@relation {arff_safe_name(csv_path.stem)}",
        "",
    ]

    for col in df.columns:
        col_type = ref_types.get(col)
        if col_type is None:
            col_type = infer_arff_type(df[col])
        header.append(f"@attribute {arff_safe_name(col)} {col_type}")

    header.extend(["", "@data"])

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(header) + "\n")
        for row in df.itertuples(index=False, name=None):
            f.write(",".join(value_to_arff(v) for v in row) + "\n")


if __name__ == "__main__":
    for csv_name, ref_arff_name in INPUTS:
        csv_path = Path(csv_name)
        ref_arff = Path(ref_arff_name)
        out_path = OUT_DIR / f"{csv_path.stem}.arff"
        convert_one(csv_path=csv_path, ref_arff=ref_arff, out_path=out_path)
        print(f"Wrote {out_path}")

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data" / "raw" / "tmtv"
(root / "val").mkdir(exist_ok=True)

for sequence in ("DaNang_03", "HoaLac_S01_07", "HoaLac_S02_05"):
    (root / "train" / sequence).rename(root / "val" / sequence) 
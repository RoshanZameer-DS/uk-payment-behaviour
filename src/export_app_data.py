"""Export the test-period forecasts the Streamlit app needs (no company identifiers).

Run: python src/export_app_data.py   (after src/download_data.py)
Re-runs run_analysis.py, then writes app/test_predictions.csv.gz with three columns:
previous filing's days to pay, the actual next days to pay, and the gradient boosting forecast.
"""
import pathlib
import runpy

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ns = runpy.run_path(str(ROOT / "src" / "run_analysis.py"))
out = pd.DataFrame({"prev_days": ns["test"]["prev_days"].to_numpy(),
                    "days": ns["y_te"],
                    "gb": ns["preds"]["gradient boosting"]}).round(3)
(ROOT / "app").mkdir(exist_ok=True)
out.to_csv(ROOT / "app" / "test_predictions.csv.gz", index=False, compression="gzip")
print("wrote", len(out), "rows")

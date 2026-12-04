"""Download the official UK Payment Practices export (Open Government Licence v3.0).

Run: python src/download_data.py   (from the project folder)
Source: https://check-payment-practices.service.gov.uk/export/csv/
Payment practices and performance reports, UK Department for Business and Trade.
Contains public sector information licensed under the Open Government Licence v3.0.
(c) Crown copyright. The file is a live export; row counts grow as companies file.
"""
import pathlib
import urllib.request

URL = "https://check-payment-practices.service.gov.uk/export/csv/"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data/raw/payment_practices.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=120) as r, open(OUT, "wb") as f:
    f.write(r.read())
print("saved", OUT, OUT.stat().st_size, "bytes")

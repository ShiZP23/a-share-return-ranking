"""Verify the aggregate release tables with Python's standard library."""
import csv
from math import isclose
from pathlib import Path
from statistics import stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(a, b, label):
    if not isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-10):
        raise ValueError(f"{label}: {a} differs from {b}")


def verify(track):
    models = {row["model"]: row for row in read(f"{track}_test.csv")}
    monthly = [r for r in read("impact.csv") if r["track"] == track]
    expected = [f"2025-{m:02}" for m in range(5, 13)] + ["2026-01"]
    if [r["month"] for r in monthly] != expected:
        raise ValueError(f"{track}: unexpected month sequence")
    selected = models["selected"]
    days = sum(int(r["n"]) for r in monthly)
    check(days, 184, "scored days")
    check(sum(int(r["stops"]) for r in monthly), 37, "fallback days")

    def mean(rows, key):
        return sum(int(r["n"]) * float(r[key]) for r in rows) / sum(int(r["n"]) for r in rows)

    for key in ("selected", "prior"):
        values = [float(r[key]) for r in monthly]
        check(mean(monthly, key), models[key]["ic"], key)
        check(stdev(values), models[key]["sd_month"], "monthly dispersion")
        check(min(values), models[key]["worst"], "weakest month")
        check(sum(v > .09 for v in values), models[key]["above"], "months over goal")
        for i in range(3):
            check(mean(monthly[3*i:3*i+3], key), models[key][f"block_{i+1}"], "block")
    gain = mean(monthly, "gain")
    check(gain, float(selected["ic"]) - float(models["no_fallback"]["ic"]), "fallback effect")
    pairs = [r for r in read("paired.csv") if r["track"] == track and r["block"] == "15"]
    if not {"no_fallback", "prior"}.issubset({r["reference"] for r in pairs}):
        raise ValueError("Primary paired contrasts are missing")
    for row in pairs:
        a, b = models[row["model"]], models[row["reference"]]
        check(row["delta_ic"], float(a["ic"]) - float(b["ic"]), "paired IC")
        check(row["gain_e6"], (float(b["mse"]) - float(a["mse"])) * 1e6, "paired MSE")
    print(f"{track:7}  Rank-IC {float(selected['ic']):.5f}  "
          f"MSE {float(selected['mse']):.10f}  fallback effect {gain:+.5f}")


if __name__ == "__main__":
    for protocol in ("fixed", "rolling"):
        verify(protocol)

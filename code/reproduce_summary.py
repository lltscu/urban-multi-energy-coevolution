"""Reproduce the paper's main comparisons from the published summaries."""

from pathlib import Path

import pandas as pd


source = Path(__file__).resolve().parents[1] / "data" / "source_data.xlsx"
tables = pd.read_excel(source, sheet_name=None, index_col=0)
plans = tables["Table1_Portfolios"]
areas = tables["Fig2_Supply_Hubs"]
protocols = tables["Fig5_Protocols"]
horizons = tables["Fig6_CoEvolution"]
districts = tables["Fig7_Four_Districts"]

for name, frame in tables.items():
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"Missing or duplicate identifier in {name}")
    if name != "Fig2_Supply_Hubs" and frame.isna().any().any():
        raise ValueError(f"Missing value in {name}")

hubs = areas[areas.Type == "Hub"]
grids = areas[areas.Type != "Hub"]
assert len(hubs) == 4 and (grids.Type == "Grid").sum() == 13
assert grids["Primary hub"].isin(hubs.index).all()
for case in ["Clustered", "Dispersed"]:
    assert hubs[f"{case} peak %"].between(0, 100).all()
    assert round(grids[f"{case} GWh per year"].sum(), 2) == 18.37
    assert round(hubs[f"{case} GWh per year"].sum(), 2) == 18.37

assert list(plans.index) == ["R", "P", "E", "E+P", "P+A", "A", "S"]
r, s = plans.loc["R"], plans.loc["S"]
eens = "2 h EENS MWh"
capex = "CAPEX CNY M"
reduction = 100 * (1 - s[eens] / r[eens])
assert round(reduction, 1) == 96.4
print(f"R to S: 2 h EENS {r[eens]:.2f} to {s[eens]:.2f} MWh (-{reduction:.1f}%)")
print(f"CAPEX: CNY {r[capex]:.2f}M to {s[capex]:.2f}M ({s[capex]-r[capex]:+.2f}M)")
for year in [2030, 2040]:
    margin = f"{year} CO2 margin t"
    print(f"{year} CO2 margin: {r[margin]:.2f} to {s[margin]:.2f} t/year")

confirmed = protocols[protocols.Status == "Confirmed"]
assert set(confirmed.index) == {"Complete menu", "Iterative feedback"}
assert (confirmed.Plan == "S").all() and len(protocols) == 4
print("\nProtocol              Rounds  Revisions  Messages  Seconds  Plan  Status")
for name, row in protocols.iterrows():
    print(f"{name:21} {row.Rounds:6d} {row.Revisions:10d} {row.Messages:9d}"
          f" {row.Seconds:8.1f}  {row.Plan:4}  {row.Status}")

cost = horizons["Discounted cost CNY M"]
savings = cost["Independent"] - cost
assert (savings - horizons["Savings CNY M"]).abs().max() < 1e-7
gain = horizons["Objective gain %"]
assert gain["Independent"] == 0 and gain["Centralized"] == 100
print("\nHorizon  Objective gain vs central  Mean savings vs independent")
for year in [1, 3, 4, 5]:
    key = f"{year}-year"
    digits = 2 if year == 1 else 1
    print(f"{key:7} {gain[key]:>25.{digits}f}%  CNY {savings[key]:.2f}M")

base = districts["R 2 h EENS MWh"]
final = districts["S 2 h EENS MWh"]
assert list(districts.index) == ["D1", "D2", "D3", "D4"]
assert abs(base["D1"] - r[eens]) < 1e-8 and abs(final["D1"] - s[eens]) < 1e-8
print("\nDistrict reductions in 2 h EENS")
for district, pct in (100 * (1 - final / base)).items():
    print(f"{district}  {pct:.1f}%")

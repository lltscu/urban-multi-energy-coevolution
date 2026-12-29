# Negotiating without sharing: co-evolution of urban multi-energy networks

The municipal hub checks offers from the electricity, cooling and gas utilities.
Site owners specify charging access, rooftop contracts, park controls and communications coverage.
The model compares four coordination protocols and six planning horizons across 16 district futures.

Run from the repository root with Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python code/run_all.py
python code/reproduce_summary.py
```

`run_all.py` solves the benchmark offline. It reads the workbook only after solving.
`reproduce_summary.py` prints the published comparisons, including the original protocol timings.

`benchmark_inputs.json` contains local corridor coordinates, site offers and utility equivalents.
For each annual port, the offer gives base energy and cost, marginal rooftop effects and transfer curves.
The first digit selects the connection and the second denotes park controls. Roof pairs follow upper-triangle order.
The transfer curves give normalized branch loading or source demand as a polynomial in transferred MW.
The one-round transfer decision is an input consent term. Changing it changes the feasible menu.
Amounts are in million CNY, electricity in MWh and carbon margins in tonnes per year.

Confidentiality agreements restrict access to the original network layouts and hourly meter readings.

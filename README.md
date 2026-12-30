# Negotiating without sharing: co-evolution of urban multi-energy networks

The hub checks utility and owner offers under four protocols and six horizons across 16 district futures.

Run from the repository root with Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python code/run_all.py
python code/reproduce_summary.py
```

`run_all.py` solves the benchmark offline. It reads the workbook only after solving.
`reproduce_summary.py` prints the published comparisons, including the original protocol timings.

`benchmark_inputs.json` contains local corridor coordinates, site offers and utility equivalents.
Annual offers index the connection and park controls. Roof pairs follow upper-triangle order.
Transfer curves give normalized branch loading or source demand as a polynomial in transferred MW.
The transfer test varies when the utility may reassign a meter after an exit-width conflict.
Meters in one L2 zone can connect to adjacent hubs. Primary hub denotes the dominant supply point.
Hub totals use meter assignments. The last two columns reproduce the labels in Fig. 2c.
Three roofs generate 474.0 MWh. Site dispatch allows grid charging and nets 451.4 MWh without exports.
The portfolio model allows only solar charging, crediting 463.37 MWh before feeder losses.
Amounts are in million CNY, electricity in MWh and carbon margins in tonnes per year.
Confidentiality agreements restrict access to the original network layouts and hourly meter readings.

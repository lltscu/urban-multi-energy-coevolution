"""Run the benchmark before reading the reference workbook."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from negotiation import prepare, transfer_trials
from rolling_msdp import WINDOWS, backward, moratorium_test, simulate

DATA = Path(__file__).resolve().parents[1] / "data"
PROTOCOLS = ("Independent", "Upfront disclosure", "Complete menu", "Iterative feedback")


def metrics(row, thresholds):
    loss, _, heat, long = row["losses"]
    margin = row["margin"]
    x, y = np.meshgrid(np.linspace(*thresholds["EENS_MWhe"]), np.linspace(*thresholds["headroom_t"]))
    coverage = [
        100 * np.mean((x >= a) & (y <= b))
        for a, b in [(loss, margin), (heat, margin), (heat, 0.7 * margin)]
    ]
    return [row["cap"], row["npc"], loss, long, margin, 0.7 * margin, *coverage]


def main():
    data = json.loads((DATA / "benchmark_inputs.json").read_text())
    case = prepare(data)
    table = case["table"]
    rights = dict(transfer_trials(data, case, PROTOCOLS))
    trials = rights["Revision only"]
    bridge = case["e"].bridge(table["R"], case["service"]["minutes"])
    first, policy, option = backward(table, data["policy"], bridge)
    results = simulate(data)
    frames = pd.read_excel(DATA / "source_data.xlsx", sheet_name=None, index_col=0)
    for name, route in case["routes"].items():
        print(
            f'{name}: {route["length"]:.1f} m, {route["crossings"]} crossings, '
            f'{route["hits"]} cells, clearance {route["gap"]:.2f} m'
        )
    for name, row in table.items():
        np.testing.assert_allclose(
            metrics(row, data["policy"]["thresholds"]),
            frames["Table1_Portfolios"].loc[name],
            atol=1e-5,
            rtol=0,
        )
    print("Plan  CAPEX   NPC vs R   2 h EENS   CO2 margin")
    for name, row in table.items():
        print(
            f'{name:4} {row["cap"]:6.3f} {row["npc"]:10.3f} {row["losses"][0]:10.2f} '
            f'{row["margin"]:12.2f}'
        )
    print("Protocol               Rounds  Revisions  Messages  Plan  Heat EENS  Status")
    for name, (rounds, messages, status) in trials.items():
        _, plan, heat, margin, _ = rounds[-1]
        menu = any(m.asset_id == "menu" for m in messages)
        revisions = 0 if menu else len(rounds) - 1
        ref = frames["Fig5_Protocols"].loc[name]
        assert (len(rounds), revisions, len(messages), plan, status) == (
            ref.Rounds,
            ref.Revisions,
            ref.Messages,
            ref.Plan,
            ref.Status,
        )
        np.testing.assert_allclose(
            [heat, margin], [ref["2 h heat EENS MWh"], ref["2030 CO2 margin t"]], atol=1e-5, rtol=0
        )
        print(
            f"{name:22} {len(rounds):6} {revisions:10} {len(messages):9} "
            f"{plan:>5} {heat:10.2f}  {status}"
        )
    print("Heat EENS:", " > ".join(f"{r[2]:.2f}" for r in rounds), "MWh")
    checks = [int(row[-1]["V1"]) for row in rounds]
    assert checks == [1] * 5
    print("V1:", *checks)
    print("Transfer rights: final plan and message count in protocol order")
    for label, runs in rights.items():
        print(label, *(f"{r[-1][1]}:{len(m)}" for r, m, _ in runs.values()))
    early, messages, status = rights["Both"]["Upfront disclosure"]
    assert (len(early), len(messages), early[-1][1], status) == (1, 27, "S", "Confirmed")
    assert all(s != "Confirmed" for _, _, s in rights["Neither"].values())
    for field in ("gross_MWh", "site_net_MWh", "purchase_credit_MWh"):
        print(field, round(sum(o[field] for o in case["pv"].values()), 3))
    print(f"MSDP: {first} to {', '.join(policy)} (mild, moderate, severe); ROV CNY {option:.3f}M")
    print("Horizon       Cost    CAPEX  Savings    Gain  Compliance  Earlier (yr)")
    for h in WINDOWS:
        name = {0: "Independent", 15: "Centralized"}.get(h, f"{h}-year")
        rows = [r for (_, _, k), r in results.items() if k == h]
        assert len(rows) == 16
        cost, cap, margin, cash, gain, gaps, advance = np.mean(
            [
                [r[k] for k in ("cost", "cap", "margin", "savings", "gain", "failures", "advance")]
                for r in rows
            ],
            axis=0,
        )
        passed = 100 * (1 - gaps / 14)
        actual = [cost, cap, margin, cash, gain, passed]
        expected = frames["Fig6_CoEvolution"].loc[name]
        for a, b, digits in zip(actual, expected, (2, 2, 1, 2, 2, 1)):
            assert round(a, digits) == round(b, digits), (name, a, b)
        digits = 2 if h == 1 else 1
        print(
            f"{name:11} {cost:8.2f} {cap:7.2f} {cash:8.2f} {gain:7.{digits}f}% "
            f"{passed:10.1f}% {advance:10.2f}"
        )


    print("Moratorium   Service gaps for lookahead of 1 to 5 years   Minimum")
    for years, gaps in moratorium_test(data, results):
        first = gaps.index(0) + 1
        print(years, *gaps, first, sep="        ")
        assert first == years


if __name__ == "__main__":
    main()

"""Owner offers in MW, MWh and million CNY."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, hstack


def annuity(rate):
    return sum((1 + rate) ** -n for n in range(1, 21))


def storage_cycle(n):
    t = np.arange(n)
    return eye(n) - coo_matrix((np.ones(n), (t, (t - 1) % n)), shape=(n, n))


def charging_offer(site, extension):
    kw = site["existing_kW"] + extension * site["addition_kW"]
    return {"EV-01": (kw, site["plugs"]), "EV-03": (site["new_kW"], site["new_plugs"])}


def charging_costs(market):
    # A column is a reachable destination and station pair. Each resource row
    # limits either peak kW or occupied plugs after incumbent demand.
    origin, site, distance = np.array(market["arcs"]).T
    origin = origin.astype(int)
    n = len(origin)
    supply = coo_matrix((np.ones(n), (origin, np.arange(n))))
    groups = [np.flatnonzero(site == j) for j in range(38)]
    costs = []
    for visits, limits in zip(market["trips"], market["limits"]):
        rows, cols, values = [], [], []
        for i, (j, _, terms) in enumerate(limits):
            for k, weight in terms:
                rows.append(i)
                cols.append(groups[j][k])
                values.append(weight)
        use = coo_matrix((values, (rows, cols)), shape=(len(limits), n))
        lp = linprog(
            np.array(visits)[origin] * distance,
            use,
            [r[1] for r in limits],
            supply,
            np.ones(len(visits)),
            method="highs",
        )
        if not lp.success:
            raise ValueError(lp.message)
        costs.append(lp.fun * 0.3 / 75 / 1e6)
    return costs


def battery(pv, tariff, storage, *, pv_only):
    n = len(pv)
    power, eta = storage["charge_MW"], storage["efficiency"]
    limit = np.minimum(power, pv) if pv_only else np.full(n, power)
    bounds = np.vstack(
        [
            np.c_[np.zeros(n), limit],
            np.tile([0, power], (n, 1)),
            np.tile([storage["soc_min_MWh"], storage["soc_max_MWh"]], (n, 1)),
        ]
    )
    balance = hstack([-eta * eye(n), eye(n) / eta, storage_cycle(n)])
    sol = linprog(
        np.r_[tariff + 0.02, 0.02 - tariff, np.zeros(n)], A_eq=balance, b_eq=np.zeros(n), bounds=bounds
    )
    if not sol.success:
        raise ValueError(sol.message)
    charge, discharge, _ = np.split(sol.x, 3)
    return pv - charge + discharge


def roof_offers(data):
    sun = 0.1 * np.array(data["sun"])
    tariff = np.resize(data["tariff"], len(sun))
    rate = data["policy"]["discount"]
    offers = {}
    for i, (r, load) in enumerate(zip(data["owners"], data["sink"]), 1):
        local = credit = sun
        if r["battery"]:
            local = battery(sun, tariff, data["storage"], pv_only=False)
            credit = battery(sun, tariff, data["storage"], pv_only=True)
        if max(local.max(), credit.max()) > load:
            raise ValueError("Insufficient local demand for the offered injection")
        floor = (r["capital"] + r["renew"] / (1 + r["irr"]) ** 10) / annuity(r["irr"])
        offers[f"PV-{i:02}"] = dict(
            price=r["capital"],
            floor=floor + r["om"],
            upkeep=r["om"] + r["renew"] / (1 + rate) ** 10 / annuity(rate),
            gross_MWh=sun.sum(),
            site_net_MWh=local.sum(),
            purchase_credit_MWh=credit.sum(),
            purchase_credit_M=credit @ tariff / 1000,
        )
    return offers


def park_offer(data):
    price = data["policy"]["park_M"]
    energy, bill = data["controls"]
    return dict(price=price, upkeep=0.01 * price, purchase_credit_MWh=energy, purchase_credit_M=bill)


def coverage(radio):
    margin = np.min(radio["terminals"], axis=2).max(axis=1)
    improved = margin + radio["gain"] * (margin < 0)
    capacity, peak, usage = np.array(radio["power"]).T
    return dict(
        endpoints=int(sum(improved >= 0)),
        sites=len(peak),
        hours=min(0.8 * 0.95 * capacity / peak),
        utilization=max(usage),
        switch_margin=np.min(radio["switches"]),
        margin=min(improved),
    )


def sign_dates(cost, allowed, required, volume, mandatory, exclusive):
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Try the separable minimum first; only coupled offers need an integer solve.
    n, m = cost.shape
    best = np.where(allowed, cost, np.inf).argmin(axis=0)
    chosen = np.zeros_like(cost)
    for j, t in enumerate(best):
        if allowed[t, j] and (cost[t, j] < 0 or mandatory[j]):
            chosen[t, j] = 1
    for a, b in exclusive:
        if chosen[:, a].sum() and chosen[:, b].sum():
            drop = max((a, b), key=lambda j: (mandatory[j] == 0, cost[best[j], j], j))
            chosen[:, drop] = 0
    if np.all(chosen.sum(axis=0) >= mandatory) and np.all((chosen @ volume).cumsum() >= required):
        return chosen

    rows = np.tile(np.eye(m), n)
    targets = np.kron(np.tri(n), volume)
    constraints = [LinearConstraint(rows, mandatory, 1), LinearConstraint(targets, required, np.inf)]
    for a, b in exclusive:
        constraints.append(LinearConstraint(rows[a] + rows[b], 0, 1))
    result = milp(
        cost.ravel(),
        integrality=1,
        bounds=Bounds(0, allowed.ravel()),
        constraints=constraints,
        options={"mip_rel_gap": 1e-4},
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(n, m).round()

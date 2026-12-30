"""Reduced utility models. Electrical response curves refer to the limiting transfer branch."""

from math import dist, sqrt

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, hstack

from tier1_hub import encode, segments, separation
from tier3_owners import annuity, storage_cycle


def accepted(request, curves):
    def feasible(power):
        for coeff in curves:
            value = 0
            for c in reversed(coeff):
                value = value * power + c
            if value > 1:
                return False
        return True

    if feasible(request):
        return request
    lo, hi = 0, request
    for _ in range(16):
        mid = (lo + hi) / 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def transfer(event, minutes=5):
    demand, coeff, *east = event
    if minutes >= 60 * len(demand):
        return sum(map(sum, demand))
    loss = 0
    for hour, (loads, polynomial) in enumerate(zip(demand, coeff)):
        # Cold loads have priority. The polynomial includes the donor's other loads.
        restored = sum(loads) - loads[2] + accepted(loads[2], [polynomial])
        if east:
            request = loads[4] if len(loads) == 5 else loads[1]
            restored += accepted(request, [c[hour] for c in east]) - request
        loss += sum(loads) - restored * np.clip(hour + 1 - minutes / 60, 0, 1)
    return loss


class Gas:
    def __init__(self, gas, corridor):
        self._model = gas
        self._main = corridor["gas"]
        self._width = corridor["widths"][1]

    def pressure(self):
        minimum = self._model["bar"]
        for tree in self._model["trees"]:
            flow = [0] + [d for _, d, _ in tree]
            for i in range(len(tree), 0, -1):
                flow[tree[i - 1][0]] += flow[i]
            p2 = [(self._model["bar"] + 1.01325) ** 2]
            for i, (parent, _, k) in enumerate(tree, 1):
                p2.append(p2[parent] - k * flow[i] ** 2)
            minimum = min(minimum, sqrt(min(p2)) - 1.01325)
        return minimum >= self._model["minimum"]

    def cells(self, pitch, salt):
        return encode(self._main, self._width, pitch, salt)

    def check(self, envelope):
        line, width = envelope
        gaps = [separation(a, b) for a in segments(line) for b in segments(self._main)]
        return gaps.count(0), max(0, min(gaps) - (width + self._width) / 2)


class Cooling:
    def __init__(self, data):
        self._load = data["equipment"]
        self._tariff = data["tariff"]

    def dispatch(self):
        for profile, capacity in zip(self._load, [8, 10, 13]):
            q = np.array(profile)
            n = len(q)
            bounds = np.vstack(
                [np.c_[np.maximum(q - 2, 0), np.minimum(q + 2, capacity)], np.tile([0.0, 4.0], (n, 1))]
            )
            bounds[-1] = 3.6
            sol = linprog(
                np.r_[np.array(self._tariff) / 5.5, np.zeros(n)],
                A_eq=hstack([-eye(n), storage_cycle(n)]),
                b_eq=-q,
                bounds=bounds,
            )
            if not sol.success:
                raise ValueError(sol.message)
            chill, soc = np.split(sol.x, 2)
            yield chill, chill / 5.5, np.minimum(np.minimum(soc, 2), np.roll(q, -1))


class Electricity:
    def __init__(self, data):
        self._grid = data["grid"]
        self._policy = data["policy"]
        self._corridor = data["corridor"]
        self._demand = data["loads"]
        self._site_losses = data["site_losses"]

    def envelope(self, key):
        return self._corridor["routes"][key], self._corridor["widths"][0]

    def routes(self, pitch, salt):
        for key, line in self._corridor["routes"].items():
            length = sum(map(dist, line, line[1:]))
            yield key, (length, encode(*self.envelope(key), pitch, salt))

    @staticmethod
    def distflow(branches):
        p, km, rating = np.array(branches).T
        q = p * np.tan(np.arccos(0.95))
        v = np.sqrt(1.02**2 - 2 * km * (0.00122 * p + 0.00105 * q))
        return v, np.hypot(p, q) / rating

    def width(self, groups):
        return groups * self._policy["cable_group_m"] + (groups - 1) * self._policy["gap_m"]

    def headroom(self, energy):
        c = self._policy
        return c["anchor_R_t"] + (c["anchor_import_kWh"] / 1000 - energy) * c["grid_factor"]

    def initial(self, site, park):
        idx = int(site != "existing")
        return self.headroom(self._demand[0] - park["purchase_credit_MWh"] + self._site_losses[idx])

    def bridge(self, base, minutes):
        c = self._policy
        loss = [transfer(ev, minutes) for ev in self._grid["R"]["events"]]
        return dict(base, losses=loss, op=0.01 * c["automation_M"] + c["sla_M"])

    def portfolios(self, pv, park, online, minutes, coupled):
        c = self._policy
        plans = {
            "R": (0, 0, 0),
            "P": (1, 0, 0),
            "E": (0, 1, 0),
            "E+P": (1, 1, 0),
            "P+A": (1, 0, 1),
            "A": (0, 1, 1),
            "S": (1, 1, 1),
        }
        rows = {}
        for name, (roof, split, auto) in plans.items():
            grid = self._grid[("R", "P", "E", "E+P")[2 * split + roof]]
            v, load = self.distflow(grid["branches"])
            owners = list(pv.values()) if roof else [park]
            energy, bill = np.add(self._demand, grid["loss"]) - np.sum(
                [[o["purchase_credit_MWh"], o["purchase_credit_M"]] for o in owners], axis=0
            )
            cap = sum(o["price"] for o in owners) + c["split_M"] * split
            op = bill + sum(o["upkeep"] for o in owners) + 0.01 * c["split_M"] * split
            cap += auto * (c["automation_M"] + c["backup_M"])
            op += auto * (0.01 * c["automation_M"] + c["sla_M"])
            delay = minutes if auto and online else 120
            loss = [
                transfer(case, minutes if auto and online else 60 * len(case[0]))
                for case in grid["events"]
            ]
            rows[name] = dict(
                pv=roof,
                split=split,
                auto=auto,
                minutes=delay,
                cap=cap,
                op=op,
                width=self.width(6),
                margin=self.headroom(energy),
                network_ok=bool(coupled and min(v) >= 0.95 and max(load) <= 1),
                losses=loss,
                heat=loss[2],
            )
        bill_base = rows["R"]["op"]
        for row in rows.values():
            row["op"] -= bill_base
            row["npc"] = row["cap"] - rows["R"]["cap"] + annuity(c["discount"]) * row["op"]
        return rows


class PortOffers:
    def __init__(self, district, policy):
        self._access = district["years"]
        self._fuel = district["fuel"]
        self._pair = {int(k): np.array(v) for k, v in district["interaction"].items()}
        self._policy = policy
        self._cache = {}

    def quote(self, year, meter, park=False, roofs=()):
        key = (year, meter, park, roofs)
        if key not in self._cache:
            row = self._access[year - 2027]
            base, gain, event = row["offers"][str(meter) + str(int(park))]
            energy, bill = base
            if roofs:
                mask = np.zeros(len(gain))
                mask[list(roofs)] = 1
                i, j = np.triu_indices(len(mask), 1)
                # Second-order loss interaction of simultaneous injections at different ports.
                delta = mask @ np.array(gain) + (mask[i] * mask[j]) @ self._pair[meter]
                energy, bill = base + delta
            c = self._policy
            ef = c["grid_factor"] * (1 - 0.03 * max(year - 2030, 0))
            target = c["carbon_cap"] + c["anchor_import_kWh"] / 1000 * (ef - c["grid_factor"])
            margin = target - energy * ef - self._fuel * 0.202
            loss = transfer(event)
            gap = max(0, loss - row["limit"])
            stage = 0 if year <= 2030 else (1 if year < 2040 else 2)
            freq = c["rates"][stage][row["heat"]]
            risk = freq * (c["voll"] * loss + c["breach"] * gap)
            self._cache[key] = (bill + self._fuel * 0.00035, margin, risk, int(gap > 0))
        return self._cache[key]

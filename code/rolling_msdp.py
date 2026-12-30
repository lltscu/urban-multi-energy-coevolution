"""Receding commitments and the separate stochastic investment tree."""

from math import ceil
from itertools import combinations

import numpy as np

from negotiation import Message
from tier1_hub import coordinate, reserve_access
from tier2_utilities import PortOffers
from tier3_owners import annuity, charging_costs, sign_dates

YEARS = range(2027, 2041)
WINDOWS = (0, 1, 3, 4, 5, 15)


class District:
    def __init__(self, data, city, travel):
        self.c = c = data["policy"]
        self.a = a = data["access"]
        u = data["annual"][city]
        self.ports = PortOffers(u, c)
        self.travel = travel
        self.df = {t: (1 + c["discount"]) ** (2026 - t) for t in range(2027, 2042)}
        self.res = {t: self.df[2040] * (1 - (2041 - t) / 20) for t in self.df}
        self.ef = {t: c["grid_factor"] * (1 - 0.03 * max(0, t - 2030)) for t in YEARS}
        self.rate = a["rate"]
        self.length = [m for m, _ in a["sections"]]
        self.path = {
            k: {j for j, (_, keys) in enumerate(a["sections"]) if k in keys}
            for k in a["roofs"] + list(a["split"]) + ["PK"]
        }
        self.price = {k: 0.3 + 0.0006 * self.size(self.path[k]) for k in a["roofs"]}
        self.price["PK"] = c["park_M"]
        self.split = {int(k): v for k, v in a["split"].items()}
        self.park = u["park_bill"]
        self.blocks = [
            [
                max(0, ceil((p * 1.1 * (1 + 0.1 * r["heat"]) - cap) / 3))
                for p, cap in zip(r["peak"], [8, 10, 13])
            ]
            for r in u["years"]
        ]

    def size(self, keys):
        return sum(self.length[j] for j in keys)

    def offers(self, dates, h, past, slots, fixed, land, carbon):
        y, end = dates[0], dates[-1]
        dt = np.array([self.df[t] for t in dates])
        ef = np.array([self.ef[t] if t >= 2030 else 0 for t in dates])
        ann = dt[::-1].cumsum()[::-1]
        factor = (dt * ef)[::-1].cumsum()[::-1]
        keys = [k for k in self.price if k not in past and self.a["release"].get(k, y) <= end]
        unused = {k: self.path[k] - slots.get(k, set()) for k in keys}
        cap = np.array([self.price[k] for k in keys])
        power = np.array([self.a["controls" if k == "PK" else "roof_MWh"] for k in keys])
        saving = np.array([self.park if k == "PK" else self.a["roof_M"] for k in keys])
        net = cap - self.rate * np.array([self.size(slots.get(k, ())) for k in keys])
        remaining = np.array([self.res[t] for t in dates]) if h > 1 else 0
        cost = np.outer(dt - remaining, net) + np.outer(ann, 0.01 * cap - saving)
        cost += land * self.rate * np.outer(dt, [self.size(unused[k]) for k in keys])
        cost -= carbon * np.outer(factor, power)
        ban = self.c["moratorium"]
        allowed = np.array(
            [
                [
                    t >= self.a["release"].get(k, y)
                    and t == fixed.get(k, t)
                    and not any(t - s < ban and self.path[j] & unused[k] for j, s in past.items())
                    for k in keys
                ]
                for t in dates
            ]
        )
        if h > 1:
            allowed &= (annuity(self.c["discount"]) * (saving - 0.01 * cap) >= cap) | (
                np.array(keys) == "PK"
            )
        pairs = [
            (j, k)
            for j, k in combinations(range(len(keys)), 2)
            if not h and self.path[keys[j]] & self.path[keys[k]]
        ]
        for a, b in self.a["alternatives"]:
            if a in keys and b in keys:
                pairs.append((keys.index(a), keys.index(b)))
            for i, j in [(a, b), (b, a)]:
                if i in keys and j in past:
                    allowed[:, keys.index(i)] = False
        must = np.array([int(k in fixed) for k in keys])
        previous = sum(self.a["controls" if k == "PK" else "roof_MWh"] for k in past)

        def bid(start, meter):
            if not keys:
                return 0, {}
            valid = allowed.copy()
            required = []
            for j, t in enumerate(dates):
                if (
                    start < t < start + ban
                    and not (h > 1 and y <= start)
                    or t == start
                    and not h
                    or h <= 1
                    and t < start < t + ban
                    and start <= 2040
                ):
                    valid[j] &= [not (unused[k] & self.path[str(meter)]) for k in keys]
                margin = self.ports.quote(t, meter if t >= start else 0)[1]
                required.append(-margin / ef[j] - previous if ef[j] else -np.inf)
            x = sign_dates(cost, valid, required, power, must, pairs)
            if x is not None:
                return float((x * cost).sum()), {keys[k]: dates[t] for t, k in zip(*np.where(x))}

        return bid

    def rollout(self, pref, h, forced=None):
        c = self.c
        sr, co2, cash, space = c["preferences"][pref]
        sr, land = sr / cash, space / cash - 1
        carbon = max(0, co2 / cash - 1) * c["carbon_price_M"]
        past, slots, fixed, history = {}, {}, {}, {}
        order = forced
        spent = npc = adjustment = failures = 0
        modules = np.zeros(3)
        trace, messages = [], []

        def exchange(src, dst, action, topic, **terms):
            m = Message(action, src, dst, topic, terms, y)
            messages.append(m)
            return m.payload

        for y in YEARS:
            end = min(2040, y + max(1, h) - 1)
            dates = range(y, end + 1)
            bid = self.offers(dates, h, past, slots, fixed, land, carbon)
            earliest = {
                i: max(
                    [y + 1]
                    + [
                        t + c["moratorium"]
                        for t, v in history.items()
                        if v & (self.path[str(i)] - slots.get("feed", set()))
                    ]
                )
                for i in self.split
            }
            options = [(2041, 4)]
            if order:
                options = [order]
            elif h <= 1:
                if self.ports.quote(y, 0)[3] and y < 2040:
                    i = min(earliest, key=lambda k: (earliest[k], self.split[k]))
                    options = [(earliest[i], i)]
            else:
                options += [(t, i) for i, first in earliest.items() for t in range(first, end + 1)]
            choices = []
            for d, i in options:
                bad = score = 0
                if y < d <= end:
                    cap = self.split[i] - self.rate * self.size(slots.get("feed", ()))
                    score = cap * (self.df[d - 1] - self.res[d])
                    score += land * self.rate * self.size(self.path[str(i)]) * self.df[d - 1]
                for t in dates:
                    base, ref, _, _ = self.ports.quote(t, 0)
                    bill, margin, risk, gap = self.ports.quote(t, i if t >= d else 0)
                    bad += gap
                    score += self.df[t] * (
                        sr * risk
                        + bill
                        - base
                        + 0.01 * self.split[i] * (t >= d)
                        + carbon * (ref - margin) * (t >= 2030)
                    )
                if forced and bad:
                    return None
                offer = bid(d, i)
                if offer is not None:
                    choices.append((bad, score + offer[0], d, i, offer[1]))
            service = {t: self.ports.quote(t, 0)[3] for t in dates}
            initial, chosen = coordinate(choices, service, order or h <= 1, exchange)
            _, _, d, i, plan = chosen
            if d == y + 1 or (h <= 1 and d <= 2040):
                order = d, i
            new = [k for k, t in plan.items() if t == y]
            paths = dict(self.path, feed=self.path[str(i)])
            work = new + (["feed"] if d == y else [])
            cap = sum(self.price[k] - self.rate * self.size(slots.get(k, ())) for k in new)
            if y < d <= end:
                plan["feed"] = d
            sections, advance = reserve_access(
                y, work, paths, slots, fixed, plan, history, h, c["moratorium"]
            )
            now = history[y]
            shared = self.size(sections) - self.size(now)
            cap -= self.rate * shared if h else 0
            past.update(dict.fromkeys(new, y))
            cap += self.rate * self.size(advance)
            if "feed" in slots:
                order = d, i
            feed = (
                self.split[i] - self.rate * self.size(slots.get("feed", ())) if y + 1 == d <= 2040 else 0
            )
            extra = np.maximum(0, self.blocks[y - 2027] - modules)
            modules += extra
            cap += feed + 1.95 * sum(extra) + (y == 2027) * (c["automation_M"] + c["backup_M"])
            spent += cap
            om = 0.01 * (spent - c["backup_M"] - feed) + c["sla_M"]
            idx = tuple(j for j, k in enumerate(self.a["roofs"]) if k in past)
            bill, margin, risk, gap = self.ports.quote(y, i if y >= d else 0, "PK" in past, idx)
            failures += gap
            tax = c["carbon_price_M"] * max(0, -margin) if y >= 2030 else 0
            npc += self.df[y] * (cap + om + bill + risk + tax + self.travel[y - 2027])
            npc -= (cap - feed) * self.res[y] + feed * self.res[y + 1]
            adjustment += self.df[y] * (
                (sr - 1) * risk + land * self.rate * self.size(now) - carbon * margin * (y >= 2030)
            )
            trace.append((y, initial[2], d, i, new, margin, gap))
        return dict(
            cost=npc,
            score=npc + adjustment,
            cap=spent,
            split=d,
            failures=failures,
            margin=margin,
            trace=trace,
            messages=messages,
        )

    def solve(self, pref, h):
        if h < 15:
            return self.rollout(pref, h)
        cases = (self.rollout(pref, h, (t, i)) for t in range(2028, 2042) for i in self.split)
        return min(filter(None, cases), key=lambda r: r["score"])


def simulate(data):
    travel = {k: charging_costs(v) for k, v in data["mobility"].items()}
    outputs = {}
    for city in data["annual"]:
        district = District(data, city, travel[city[0]])
        for pref in data["policy"]["preferences"]:
            runs = {h: district.solve(pref, h) for h in WINDOWS}
            ref, central = runs[0], runs[15]
            for h, r in runs.items():
                r["savings"] = ref["cost"] - r["cost"]
                r["gain"] = 100 * (ref["score"] - r["score"]) / (ref["score"] - central["score"])
                r["advance"] = ref["split"] - r["split"]
                outputs[city, pref, h] = r
    return outputs


def moratorium_test(data, results):
    travel = {k: charging_costs(v) for k, v in data["mobility"].items()}
    for years in (3, 4, 5):
        policy = dict(data["policy"], moratorium=years)
        inputs = dict(data, policy=policy)
        gaps = np.zeros(5, dtype=int)
        for city in data["annual"]:
            district = District(inputs, city, travel[city[0]])
            for pref in policy["preferences"]:
                for h in range(1, 6):
                    key = city, pref, h
                    if years == data["policy"]["moratorium"] and key in results:
                        run = results[key]
                    else:
                        run = district.solve(pref, h)
                    gaps[h - 1] += run["failures"]
        yield years, gaps.tolist()


def backward(table, policy, bridge):
    p = policy["probability"]
    odds = [0.45 * (1 - p), 0.55 * (1 - p), p]
    transition = [[1 - 0.65 * p, 0.65 * p, 0], [0, 1 - 0.8 * p, 0.8 * p], [0, 0, 1]]
    discount = 1 + policy["discount"]
    costs = {
        "split": policy["split_M"] * (1 + policy["delay"]),
        "pv": table["P"]["cap"],
        "auto": policy["automation_M"] + policy["backup_M"],
    }
    flags = {k: {a for a in costs if v[a]} for k, v in table.items()}
    limits = [ceil(10 * x) / 10 for x in table["P+A"]["losses"][:2]]
    limits.append((table["P+A"]["heat"] + table["S"]["heat"]) / 2)

    def annual(k, stage, z):
        r = bridge if k == "bridge" else table[k]
        loss = r["losses"][z]
        gap = max(0, loss - limits[z])
        risk = policy["rates"][stage][z] * (policy["voll"] * loss + policy["breach"] * gap)
        tax = policy["carbon_price_M"] * max(0, -r["margin"] * (1 - 0.15 * stage))
        return r["op"] + risk + tax, gap

    def period(k, stage, z):
        flow, gap = annual(k, stage, z)
        penalty = policy["severe_penalty"][int(stage == 2)] * gap if z == 2 else 0
        years = 10 if stage == 2 else 5
        return (penalty + flow * sum(discount**-i for i in range(1, years + 1))) / discount ** (5 * stage)

    tail = {
        (k, z): period(k, 1, z) + sum(w * period(k, 2, i) for i, w in enumerate(row))
        for k in table
        for z, row in enumerate(transition)
    }
    adaptive, fixed, branch = {}, {}, {}
    for k in table:
        adaptive[k] = fixed[k] = table[k]["cap"] + period(k, 0, 0)
        branch[k] = []
        for z, weight in enumerate(odds):
            values = {}
            for u in table:
                if not flags[k] <= flags[u]:
                    continue
                added = flags[u] - flags[k]
                if "split" in added and policy["moratorium"] > 5:
                    continue
                target = annual(u, 1, z)[0]
                lag = (annual(k, 1, z)[0] - target) / discount**6
                if "split" in added:
                    temp = {"E": "R", "E+P": "P", "S": "P+A", "A": "bridge"}[u]
                    lag += (annual(temp, 1, z)[0] - target) / discount**7
                values[u] = tail[u, z] + lag + sum(costs[j] for j in added) / discount**5
            adaptive[k] += weight * min(values.values())
            fixed[k] += weight * values[k]
            branch[k].append(min(values, key=values.get))
    first = min(adaptive, key=adaptive.get)
    return first, branch[first], min(fixed.values()) - adaptive[first]

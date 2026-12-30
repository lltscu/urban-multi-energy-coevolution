"""Boundary clauses, corridor cells and version-specific feasibility cuts."""

from hashlib import sha256
from math import dist, floor


def parse(text, fields, parser=None):
    pairs = parser(text) if parser else dict(t.split("=") for t in text.split(";"))
    if set(pairs) != set(fields):
        raise ValueError("Unexpected fields in clause")
    result = {k: int(v) for k, v in pairs.items()}
    if any(v not in fields[k] for k, v in result.items()):
        raise ValueError("Value outside the admissible domain")
    return result


def segments(line):
    for (x, y), (u, v) in zip(line, line[1:]):
        if x != u and y != v:
            raise ValueError("Expected orthogonal local sections")
        yield min(x, u), min(y, v), max(x, u), max(y, v)


def separation(a, b):
    x = max(a[0] - b[2], b[0] - a[2], 0)
    y = max(a[1] - b[3], b[1] - a[3], 0)
    return dist((x, y), (0, 0))


def encode(line, width, pitch, salt):
    cells = set()
    r = width / 2
    for s in segments(line):
        for i in range(floor((s[0] - r) / pitch), floor((s[2] + r) / pitch) + 1):
            for j in range(floor((s[1] - r) / pitch), floor((s[3] + r) / pitch) + 1):
                box = (i * pitch, j * pitch, (i + 1) * pitch, (j + 1) * pitch)
                if separation(s, box) <= r:
                    cells.add(sha256(salt + f"{i}:{j}".encode()).digest())
    return cells


def screen(electric, gas, pitch):
    from secrets import token_bytes

    salt = token_bytes(16)
    protected = gas.cells(pitch, salt)
    result = {}
    for name, (length, cells) in electric.routes(pitch, salt):
        crossings, gap = gas.check(electric.envelope(name))
        result[name] = dict(length=length, hits=len(cells & protected), crossings=crossings, gap=gap)
    return result


class Hub:
    dependencies = (
        ({"extension"}, "EV", "parcel"),
        ({"connection", "contact"}, "G", "gas"),
        ({"connection", "shared"}, "C", "separate"),
        ({"separate", "shortfall"}, "BS", "automation"),
        ({"automation", "capital"}, "PV", "finance"),
    )

    def __init__(self, policy, clearance, limit):
        self.width = policy["reserved_m"]
        self.clearance = clearance
        self.limit = limit
        self.cuts = set()

    def query(self, facts):
        return next(
            (
                (agent, topic)
                for needs, agent, topic in self.dependencies
                if needs <= facts and topic not in self.cuts
            ),
            None,
        )

    def check(self, row, route, site_ok, minutes):
        service = row["heat"] <= self.limit and row["minutes"] <= minutes
        return dict(
            V1=row["network_ok"],
            V2=site_ok and route["gap"] >= self.clearance and row["width"] <= self.width,
            V3=bool(row["split"] and service and row["margin"] >= 0),
        )

    def eligible(self, table, consent, minutes, route):
        return [
            k
            for k, v in table.items()
            if (not v["pv"] or consent["PV"])
            and (not v["split"] or consent["C"])
            and (not v["auto"] or consent["BS"])
            and all(self.check(v, route, True, minutes).values())
        ]


def reserve_access(year, jobs, paths, slots, commitments, schedule, history, horizon, ban):
    fresh = [paths[k] - slots.get(k, set()) for k in jobs]
    current = set().union(*fresh)
    if any(year - t < ban and current & used for t, used in history.items()):
        raise ValueError("Access conflicts with an earlier project")
    history[year] = current
    sections = [j for s in fresh for j in s]
    for k in jobs:
        slots.pop(k, None)
        commitments.pop(k, None)
    advance = []
    if horizon > 1:
        for k, t in schedule.items():
            if t <= year:
                continue
            if t >= year + horizon:
                raise ValueError("Offer outside the information window")
            reserve = (paths[k] & current) - slots.get(k, set())
            if reserve:
                slots.setdefault(k, set()).update(reserve)
                advance.extend(reserve)
                if k != "feed":
                    commitments[k] = t
    return sections, advance


def coordinate(choices, service, ordered, exchange):
    # A supply offer carries its date and service exposure, not the utility's bids.
    initial = min(choices, key=lambda x: x[1:4])
    if ordered or not initial[0]:
        return initial, initial
    missed = [t for t, gap in service.items() if gap and t < initial[2]]
    if not missed:
        return initial, initial
    reply = exchange("C", "H", "R", "cooling", deadline=min(missed))
    cut = exchange("H", "E", "R", "supply", **reply)
    timely = [v for v in choices if not v[0] and v[2] <= cut["deadline"]]
    revised = min(timely or choices, key=lambda x: x[:4])
    exchange("E", "H", "R" if revised[0] else "A", "supply", ready=revised[2])
    return initial, revised

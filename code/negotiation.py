"""Boundary exchange for the four planning protocols."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from tier1_hub import Hub, parse, screen
from tier2_utilities import Cooling, Electricity, Gas
from tier3_owners import annuity, charging_offer, coverage, park_offer, roof_offers


@dataclass(frozen=True)
class Message:
    action: str
    sender: str
    recipient: str
    asset_id: str
    payload: dict
    version: int

    def __post_init__(self):
        if self.action not in {"P", "Q", "R", "A"} or self.version < 0:
            raise ValueError("Invalid boundary message")


def prepare(data, parser=None):
    terms = data["terms"]
    binary = {0, 1}
    site = parse(terms["parcel"], {"extension": binary}, parser)
    gas = parse(terms["gas"], {"crossing": binary}, parser)
    consent = parse(terms["transfer"], {"upfront": binary, "revision": binary}, parser)
    service = parse(terms["outage"], {"minutes": range(1, 121), "backup": range(1, 25)}, parser)
    radio = coverage(data["radio"])
    online = (
        radio["endpoints"] == 43
        and radio["switch_margin"] >= 0
        and radio["hours"] >= service["backup"]
        and radio["utilization"] <= 1
    )
    e = Electricity(data)
    g = Gas(data["gas"], data["corridor"])
    routes = screen(e, g, data["corridor"]["cell"])
    cooling = list(Cooling(data).dispatch())
    coupled = g.pressure() and all(
        np.allclose(p * 5.5, q) and min(p) >= 0 and min(store) >= 0 for q, p, store in cooling
    )
    pv = roof_offers(data)
    park = park_offer(data)
    table = e.portfolios(pv, park, online, service["minutes"], coupled)
    limit = (table["P+A"]["heat"] + table["S"]["heat"]) / 2
    return dict(
        e=e,
        table=table,
        park=park,
        pv=pv,
        routes=routes,
        limit=limit,
        radio=radio,
        service=service,
        online=online,
        consent=consent,
        gas=gas,
        site=site,
    )


def transfer_trials(data, case, protocols):
    for label, consent in (
        ("Revision only", case["consent"]),
        ("Both", dict(upfront=1, revision=1)),
        ("Neither", dict(upfront=0, revision=0)),
    ):
        trial = dict(case, consent=consent)
        yield label, {p: negotiate(data, trial, p) for p in protocols}


def negotiate(data, case, protocol):
    c, table, e = data["policy"], case["table"], case["e"]
    upfront = protocol == "Upfront disclosure"
    menu = protocol == "Complete menu"
    hub = Hub(c, data["corridor"]["clearance"], case["limit"])
    messages, rounds = [], []
    version = 0
    minutes = case["service"]["minutes"]
    routes = dict(case["routes"], existing=dict(length=0, gap=float("inf"), hits=0))
    choice = "existing"
    plan = "R"

    def send(src, dst, action, asset, **payload):
        messages.append(Message(action, src, dst, asset, payload, version))
        return payload

    def evaluate():
        row = table[plan].copy()
        if choice in ("existing", "A"):
            row["margin"] = e.initial(choice, case["park"])
        site = choice != "existing" or bool(case["site"]["extension"])
        checks = hub.check(row, routes[choice], site, minutes)
        send("E", "H", "P", choice, plan=plan, heat=row["heat"], margin=row["margin"])
        passed = all(checks.values())
        send("H", "E", "A" if passed else "R", choice, **checks)
        rounds.append((choice, plan, row["heat"], row["margin"], checks))
        return passed

    def select():
        candidates = dict(routes)
        if "parcel" in hub.cuts:
            candidates.pop("existing")
        if "gas" in hub.cuts:
            candidates = {k: r for k, r in candidates.items() if r["gap"] >= hub.clearance}
        return min(candidates, key=lambda k: candidates[k]["length"])

    def finance():
        send("E", "H", "Q", "switches", target=minutes)
        send("H", "BS", "Q", "coverage", hours=case["service"]["backup"])
        response = send("BS", "H", "P", "coverage", available=case["online"], **case["radio"])
        send("H", "E", "R", "switches", **response)
        rights = case["pv"]
        floors = sum(o["floor"] for o in rights.values())
        annual = -table["P"]["npc"] / annuity(c["discount"])
        share = ceil(100 * floors / annual) if annual > 0 else 0
        send("E", "PV", "Q", "roofs", share_pct=share)
        votes = []
        for name, offer in rights.items():
            pay = annual * share / 100 * offer["floor"] / floors
            votes.append(send("PV", "E", "A", name, signed=pay >= offer["floor"] and share <= 100))
        ok = dict(PV=all(v["signed"] for v in votes), BS=response["available"], C=split)
        eligible = hub.eligible(table, ok, minutes, routes[choice])
        send("H", "E", "R", "selection", eligible=eligible)
        if not eligible:
            return plan
        best = min(eligible, key=lambda k: table[k]["npc"])
        send("E", "H", "P", "selection", plan=best)
        return best

    split = False
    if menu:
        send("E", "H", "P", "menu", plans=list(table), routes=list(routes))
    if not upfront:
        choice = select()
        send("E", "H", "P", choice, length=routes[choice]["length"])
        evaluate()
    passed = False
    while not passed and protocol != "Independent":
        facts = {"extension"} if choice == "existing" and "parcel" not in hub.cuts else {"connection"}
        if routes[choice]["hits"]:
            facts.add("contact")
        if not split:
            facts.add("shared")
        elif table[plan]["heat"] > hub.limit:
            facts.update({"separate", "shortfall"})
        query = hub.query(facts)
        if not query:
            break
        actor, topic = query
        if actor == "EV":
            send("H", "E", "Q", "parcel", site="EV-01")
            send("E", actor, "Q", "EV-01", increment=data["ev_site"]["addition_kW"])
            reply = charging_offer(data["ev_site"], case["site"]["extension"])
            send(actor, "E", "A", "EV-01", capacity=reply["EV-01"])
            if reply["EV-01"][0] > data["ev_site"]["existing_kW"]:
                hub.cuts.add("parcel")
                continue
            hub.cuts.add(topic)
        elif actor == "G":
            send("H", actor, "Q", choice, cells=routes[choice]["hits"])
            answer = send(actor, "H", "A", choice, **case["gas"])
            if not answer["crossing"]:
                hub.cuts.add(topic)
            else:
                break
        elif actor == "C":
            send("H", actor, "Q", "cooling", loss=table[plan]["heat"], limit=hub.limit)
            request = send(actor, "H", "P", "cooling", sources=3)
            send("H", "E", "R", "supply", **request)
            breach = e.width(7) > hub.width
            allowed = case["consent"]["upfront"] or (not upfront and case["consent"]["revision"])
            transfer = bool(breach and allowed)
            width = e.width(7 - transfer)
            split = width <= hub.width
            send("E", "H", "P", "supply", transfer=transfer, width=width)
            if split:
                plan = "E"
            hub.cuts.add(topic)
        else:
            plan = finance()
            hub.cuts.add(topic)
        if actor in ("EV", "G"):
            choice = select()
            if not (menu or upfront):
                send("H", "E", "R", topic, excluded=sorted(hub.cuts))
                send("E", "H", "P", choice, length=routes[choice]["length"])
        if menu or upfront:
            if actor != "C":
                continue
            plan = finance()
            send("H", "E", "R", "access", route=choice)
            version = int(menu)
        else:
            version += 1
        passed = evaluate()
        if passed or menu or upfront:
            break
    if passed:
        for owner in ("E", "C", "G", "BS"):
            send(owner, "H", "A", choice, plan=plan)
        send("H", "E", "A", choice, plan=plan)
    status = "Confirmed" if passed else ("Deferred" if upfront else "Unconfirmed")
    return rounds, messages, status

"""Summarize measured tables without loading either policy."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).with_name("results")


def rows(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def asset(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def metrics():
    trajectories = rows("trajectories")
    for key in ("within", "cross", "scrambled", "dct_2"):
        yield f"Reflex {key}", np.mean([float(r[key]) for r in trajectories])
    for r in rows("noise"):
        if r["mode"] in ("ramp", "constant", "last", "random"):
            yield "Reflex " + r["mode"], float(r["position"])
    for hand, values in zip(("left", "right"), asset("codec")["share"][1], strict=True):
        yield "Ora token 2 " + hand + " grip", values[2]
    for row in rows("reversals"):
        yield "Ora reversal " + row["anchor"], int(row["correct"]) / int(row["total"])
    yield "Ora token 5 credit", float(rows("prefix")[-1]["credit"])
    for row in rows("recall"):
        yield f"Ora {row['source']} {row['tokens']}", int(row["refine"]) / int(row["total"])

    patch = asset("patching")
    for mode in ("front", "control"):
        yield f"Reflex heads {mode}", patch["passage"][mode][patch["lead_ms"].index(200)]
    branch = asset("branches")
    for i, decision in enumerate(branch["decisions"]):
        yield f"Ora action share at {decision}", branch["action_share"][i][0]
        yield f"Ora mediated share at {decision}", branch["mediated_share"][i][0]
    for key in ("endpoint", "path"):
        yield f"Ora {key}", asset("endpoints")[key][0]


if __name__ == "__main__":
    for key, value in metrics():
        print(f"{key:32} {value:8.2%}")

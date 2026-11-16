"""§3.7 DL1 — delayed evaluation, registered. A scratch pilot on 11 of T8's own open positions (8-14 stones) at 20M
lookups of the rule's facts each found best-first proving with maps and delayed evaluation (harness.delayed, no
guide) proving 7, against 3 for best-first proving with maps that evaluates every new position (harness.best_first).
DL1 tests that on a fresh sample: the side's positions of T8's game (Z2's, written in c49_t8.json.gz), `per` for each
count of stones in `stones`, drawn with `seed`, leaving out those the empty map wins outright and the pilots' own
(`pilot_per` for each of `pilot_stones`, drawn with `pilot_seed`). Each position is given to both arms with the same
work (`work` lookups of the rule's facts; the step that crosses it finishes), `trials` trials a map search, the bound
`bound`, `reuse` recent maps, composition on, and `ceiling` seconds as a safeguard; a position either arm cut short
is left out of the counts and reported. Judged:

  - delayed_vs_eager — delayed evaluation proves at least `support` times as many of the counted positions:
    supported; at most `refute` times as many: refuted; inconclusive between, or when fewer than `min_positions`
    are counted;
  - sound — every proof either arm gives, counted or not, passes the check the proof test runs on it, and the
    solver, as a grader only, finds every proved position won.

No arm reads a solver; the solver's values are taken after both arms have finished."""
from __future__ import annotations

from harness.floor_bf1 import verdict
from harness.floor_t8 import SPEC as T8

ARMS = ("delayed", "eager")
SPEC = {"rule": T8["rule"], "source": T8["file"], "file": "c49_dl1.json.gz", "stones": (8, 10, 12, 14, 16),
        "per": 12, "seed": 23, "pilot_stones": (8, 10, 12, 14), "pilot_per": 4, "pilot_seed": 17,
        "work": 20_000_000, "trials": 50, "bound": 5000, "reuse": 8, "cap": 200_000, "ceiling": 3600,
        "support": 2.0, "refute": 1.2, "min_positions": 40}
SETTINGS = ("rule", "source", "stones", "per", "seed", "pilot_stones", "pilot_per", "pilot_seed", "work", "trials",
            "bound", "reuse", "cap", "ceiling")


def settings(spec: dict) -> dict:
    return {k: list(spec[k]) if isinstance(spec[k], tuple) else spec[k] for k in SETTINGS}


def dl1_report(e: dict, source: dict, spec: dict, check) -> dict:
    """`check(row, arm)` re-checks the proof `arm` gave at `row`, independently of the run's own word."""
    if (e.get("spec") != "harness.floor_dl1" or e.get("settings") != settings(spec)
            or e.get("source_sha256") != source.get("sha256")):
        return {"included": 0, "cut": 0, "proved": {}, "delayed_vs_eager": "not_run", "sound": "not_run"}
    rows = e["positions"]
    counted = [r for r in rows if not any(r["arms"][arm]["ceiling"] for arm in ARMS)]
    proved = {arm: sum(r["arms"][arm]["result"] is True for r in counted) for arm in ARMS}
    enough = len(counted) >= spec["min_positions"]
    proofs = [(r, arm) for r in rows for arm in ARMS if r["arms"][arm]["result"] is True]
    sound = ("inconclusive" if not proofs
             else "supported" if all(check(r, arm) and r["value"] > 0 for r, arm in proofs) else "refuted")
    return {"included": len(counted), "cut": len(rows) - len(counted), "proved": proved,
            "delayed_vs_eager": verdict(proved["delayed"], proved["eager"], spec) if enough else "inconclusive",
            "sound": sound}

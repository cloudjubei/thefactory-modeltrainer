"""§3.7 DL1 — reads T8's file back, draws harness.floor_dl1's fresh sample of the side's positions (leaving out those
the empty map wins outright and the pilots' own), gives each to both arms (best-first proving with maps and delayed
evaluation; best-first proving with maps evaluating every new position) with the same work in lookups of the rule's
facts, on `--workers` processes, stores every proof, and only then asks the solver, as a grader, for each position's
value.

    PYTHONPATH=. .venv/bin/python scripts/c4_delayed.py --workers 4"""
from __future__ import annotations

import argparse
import base64
import random
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from games.connect4 import COLS, ROWS, C4State, Connect4  # noqa: E402
from harness.best_first import BestFirst  # noqa: E402
from harness.c4_oracle import solve  # noqa: E402
from harness.composed import check  # noqa: E402
from harness.delayed import Delayed  # noqa: E402
from harness.evidence import load_evidence, save_evidence  # noqa: E402
from harness.fast_facts import FastFacts  # noqa: E402
from harness.floor_dl1 import ARMS, SPEC, settings  # noqa: E402
from harness.floor_t1 import mirror_cells  # noqa: E402
from harness.position_walk import decode_strategy  # noqa: E402
from harness.self_proof import Prover, Replies, bounded_search, failing  # noqa: E402
from harness.steady_state import Facts  # noqa: E402

CHECK_CAP = 10_000_000
RULE = {k: v for k, v in SPEC["rule"].items() if k != "n_levels"}
LEVELS = SPEC["rule"]["n_levels"]


class Counted(FastFacts):
    work = 0

    def _entry(self, state):
        self.work += 1
        return super()._entry(state)


class WorkSpent:
    def _spent(self) -> bool:
        return super()._spent() or self.prover.facts.work >= SPEC["work"]


class EagerWork(WorkSpent, BestFirst):
    pass


class DelayedWork(WorkSpent, Delayed):
    pass


def _by_stones(nodes: dict, n: int) -> list:
    return sorted(k for k in nodes if sum(v != 0 for v in k[0]) == n)


def sample(nodes: dict) -> list:
    """[(stones, board, to_move)]: `per` of the side's positions for each count of stones, none the empty map wins
    outright and none of the pilots'."""
    pilots = set()
    for n in SPEC["pilot_stones"]:
        own = _by_stones(nodes, n)
        random.Random(SPEC["pilot_seed"]).shuffle(own)
        pilots.update(own[:SPEC["pilot_per"]])
    facts = FastFacts(Connect4(), **RULE)
    rng = random.Random(SPEC["seed"])
    out = []
    for n in SPEC["stones"]:
        pool = [k for k in _by_stones(nodes, n) if k not in pilots]
        rng.shuffle(pool)
        picked = 0
        for board, to_move in pool:
            if picked == SPEC["per"]:
                break
            s = C4State(tuple(board), to_move, None, False)
            if failing(facts, s, {}, LEVELS, None, SPEC["cap"], limit=0)["status"] == "ok":
                continue
            out.append((n, tuple(board), to_move))
            picked += 1
    return out


def _proof(strategy: dict) -> dict:
    return {"nodes": [[list(k[0]), k[1], n] for k, n in strategy["nodes"].items()],
            "maps": [[[c, v] for c, v in sorted(m.items())] for m in strategy["maps"]]}


def run(job: tuple) -> dict:
    board, to_move, index, arm = job
    facts = Counted(Connect4(), limit=500_000, **RULE)
    state = C4State(board, to_move, None, False)
    t0 = time.monotonic()
    deadline = t0 + SPEC["ceiling"]
    search = bounded_search(facts, LEVELS, random.Random(index), SPEC["cap"], evaluations=SPEC["trials"],
                            replies=Replies(facts.game, limit=300_000))
    prover = Prover(facts, LEVELS, SPEC["cap"], reuse_window=SPEC["reuse"], deadline=deadline,
                    search_below=SPEC["bound"], compose=True, search=search)
    best = (DelayedWork(prover, None, deadline=deadline) if arm == "delayed"
            else EagerWork(prover, deadline=deadline))
    result = best.prove(state)
    seconds = time.monotonic() - t0
    out = {"result": result, "work": facts.work, "evaluations": best.evaluations, "expansions": best.expansions,
           "seconds": round(seconds, 1), "ceiling": seconds >= SPEC["ceiling"]}
    if result:
        strategy = prover.strategy(state)
        out.update(proof=_proof(strategy),
                   checked=check(Facts(Connect4(), **RULE), state, strategy, LEVELS, CHECK_CAP)["won"])
    print(f"{index} {arm} {out['result']} work {out['work']} {out['seconds']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source", default=str(ROOT / "evidence" / SPEC["source"]))
    ap.add_argument("--out", default=str(ROOT / "evidence" / SPEC["file"]))
    args = ap.parse_args()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.time()
    game = Connect4()
    source = load_evidence(args.source)
    strategy = decode_strategy(FastFacts(game, **RULE), game.initial_state(), LEVELS, mirror_cells(ROWS, COLS),
                               base64.b64decode(source["file"]))
    picked = sample(strategy["nodes"])
    print(f"source read, {len(picked)} positions sampled, {time.time() - t0:.0f}s", flush=True)
    jobs = [(board, to_move, i, arm) for i, (_, board, to_move) in enumerate(picked) for arm in ARMS]
    with Pool(args.workers) as pool:
        results = pool.map(run, jobs, chunksize=1)
    print(f"arms done, {time.time() - t0:.0f}s", flush=True)
    with Pool(args.workers) as pool:
        values = pool.map(solve, [(board, to_move) for _, board, to_move in picked], chunksize=1)
    rows = [{"stones": stones, "board": list(board), "to_move": to_move, "value": value,
             "arms": dict(zip(ARMS, results[len(ARMS) * i: len(ARMS) * (i + 1)]))}
            for i, ((stones, board, to_move), value) in enumerate(zip(picked, values))]
    save_evidence(args.out, {
        "started": started, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec": "harness.floor_dl1", "settings": settings(SPEC), "source_sha256": source["sha256"],
        "positions": rows, "seconds": round(time.time() - t0, 1)})
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

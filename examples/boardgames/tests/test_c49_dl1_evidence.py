"""§3.7 DL1 — PRE-REGISTERED claims on delayed evaluation, judged by harness.floor_dl1 from evidence/c49_dl1.json.gz
(scripts/c4_delayed.py): on a fresh sample of the side's positions of T8's game, at the same work, best-first proving
with maps and delayed evaluation proves at least twice as many as best-first proving with maps that evaluates every
new position; and every proof either arm gives holds. Each stored proof is rebuilt here and played by
harness.composed's check, independently of the run's own word."""
from __future__ import annotations

from functools import lru_cache

import pytest

from games.connect4 import C4State, Connect4
from harness.composed import check
from harness.floor_dl1 import SPEC, dl1_report
from harness.steady_state import Facts
from tests.test_c49_z2_evidence import EVIDENCE, _evidence

FILES = (SPEC["file"], SPEC["source"])
CHECK_CAP = 10_000_000
pytestmark = pytest.mark.skipif(
    not all((EVIDENCE / f).exists() for f in FILES),
    reason="evidence/ is gitignored and these files are not on this machine — restore them to run the proofs")


def _strategy(proof: dict) -> dict:
    return {"nodes": {(tuple(board), to_move): node for board, to_move, node in proof["nodes"]},
            "maps": [{c: v for c, v in m} for m in proof["maps"]]}


def _check(row: dict, arm: str) -> bool:
    facts = Facts(Connect4(), **{k: v for k, v in SPEC["rule"].items() if k != "n_levels"})
    state = C4State(tuple(row["board"]), row["to_move"], None, False)
    proof = row["arms"][arm].get("proof")
    return proof is not None and check(facts, state, _strategy(proof), SPEC["rule"]["n_levels"], CHECK_CAP)["won"]


@lru_cache(maxsize=1)
def _report() -> dict:
    return dl1_report(_evidence(SPEC["file"]), _evidence(SPEC["source"]), SPEC, _check)


def test_c49_dl1_delayed_evaluation_proves_twice_as_many():
    assert _report()["delayed_vs_eager"] == "supported"


def test_c49_dl1_delayed_vs_eager_is_undecidable():
    assert _report()["delayed_vs_eager"] in {"inconclusive", "not_run"}


def test_c49_dl1_every_proof_holds():
    assert _report()["sound"] == "supported"


def test_c49_dl1_soundness_is_undecidable():
    assert _report()["sound"] in {"inconclusive", "not_run"}

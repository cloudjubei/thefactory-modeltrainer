"""Direct tests for harness/floor_dl1.py — the judge of §3.7's registered run: best-first proving with maps and
delayed evaluation against best-first proving with maps that evaluates every new position, at the same work, on
positions neither cut short; and every proof sound."""
from __future__ import annotations

from harness.floor_dl1 import ARMS, SPEC, dl1_report, settings
from harness.floor_t8 import SPEC as T8

SOURCE = {"sha256": "t8"}
JUDGED = {**SPEC, "min_positions": 4}


def _row(delayed, eager, value=1, ceiling=()):
    out = {"value": value, "arms": {}}
    for arm, result in zip(ARMS, (delayed, eager)):
        out["arms"][arm] = {"result": result, "ceiling": arm in ceiling}
    return out


def _evidence(rows, spec=JUDGED, sha="t8"):
    return {"spec": "harness.floor_dl1", "settings": settings(spec), "source_sha256": sha, "positions": rows}


def _report(rows, check=lambda row, arm: True, spec=JUDGED, **kwargs):
    return dl1_report(_evidence(rows, spec, **kwargs), SOURCE, spec, check)


def test_the_spec_reads_t8_s_game_under_its_rule_with_the_pilots_settings():
    assert SPEC["source"] == T8["file"] == "c49_t8.json.gz" and SPEC["rule"] == T8["rule"]
    assert SPEC["file"] == "c49_dl1.json.gz" and SPEC["stones"] == (8, 10, 12, 14, 16)
    assert (SPEC["per"], SPEC["seed"], SPEC["work"], SPEC["trials"], SPEC["bound"], SPEC["reuse"]) == (
        12, 23, 20_000_000, 50, 5000, 8)
    assert (SPEC["support"], SPEC["refute"], SPEC["min_positions"], SPEC["ceiling"]) == (2.0, 1.2, 40, 3600)
    assert (SPEC["pilot_seed"], SPEC["pilot_per"], SPEC["pilot_stones"]) == (17, 4, (8, 10, 12, 14))
    assert ARMS == ("delayed", "eager")


def test_the_counts_are_over_the_positions_neither_arm_cut_short():
    rows = [_row(True, False)] * 4 + [_row(True, True, ceiling=("eager",)), _row(None, True, ceiling=("delayed",))]
    r = _report(rows)
    assert r["included"] == 4 and r["proved"] == {"delayed": 4, "eager": 0} and r["cut"] == 2
    assert r["delayed_vs_eager"] == "supported"


def test_twice_as_many_supports_six_fifths_refutes_and_between_is_inconclusive():
    def judged(delayed, eager, n=10):
        rows = [_row(i < delayed, i < eager) for i in range(n)]
        return _report(rows)["delayed_vs_eager"]
    assert [judged(8, 4), judged(7, 4), judged(5, 4), judged(4, 4), judged(3, 4)] == [
        "supported", "inconclusive", "inconclusive", "refuted", "refuted"]
    assert judged(1, 0) == "supported" and judged(0, 0) == "refuted"


def test_too_few_positions_is_inconclusive():
    r = _report([_row(True, False)] * 3)
    assert r["delayed_vs_eager"] == "inconclusive" and r["included"] == 3
    exactly = _report([_row(True, False)] * 4)
    assert exactly["included"] == 4 and exactly["delayed_vs_eager"] == "supported"


def test_every_proof_must_check_and_be_a_win_by_the_grader():
    rows = [_row(True, True)] * 4
    assert _report(rows)["sound"] == "supported"
    assert _report(rows, check=lambda row, arm: arm != "eager")["sound"] == "refuted"
    assert _report([_row(True, False, value=0)] + rows)["sound"] == "refuted"
    assert _report([_row(False, True, value=-1)] + rows)["sound"] == "refuted"
    assert _report([_row(True, False, ceiling=("delayed",))] + rows,
                   check=lambda row, arm: not row["arms"]["delayed"]["ceiling"])["sound"] == "refuted"


def test_soundness_with_no_proof_at_all_is_inconclusive():
    assert _report([_row(None, False)] * 4)["sound"] == "inconclusive"


def test_a_run_off_its_spec_or_its_source_is_not_run():
    rows = [_row(True, False)] * 4
    neither = {"delayed_vs_eager": "not_run", "sound": "not_run"}
    assert {k: v for k, v in dl1_report({**_evidence(rows), "spec": "harness.floor_bf1"}, SOURCE, JUDGED,
                                        lambda r, a: True).items() if k in neither} == neither
    assert {k: v for k, v in _report(rows, sha="other").items() if k in neither} == neither
    other = {**JUDGED, "work": 400}
    assert {k: v for k, v in dl1_report(_evidence(rows, other), SOURCE, JUDGED, lambda r, a: True).items()
            if k in neither} == neither


def test_a_position_neither_proved_nor_refuted_is_not_counted_as_proved():
    r = _report([_row(None, None)] * 3 + [_row(True, False)] * 2)
    assert r["included"] == 5 and r["proved"] == {"delayed": 2, "eager": 0}


def test_a_run_on_another_sample_of_pilot_positions_is_not_run():
    other = {**JUDGED, "pilot_seed": 18}
    r = dl1_report(_evidence([_row(True, False)] * 4, other), SOURCE, JUDGED, lambda r, a: True)
    assert r["delayed_vs_eager"] == r["sound"] == "not_run"

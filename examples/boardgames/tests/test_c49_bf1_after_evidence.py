"""§3.7 BF1 — finding registered AFTER the data, from evidence/c49_bf1.json.gz: what each arm proved. Of the 94
positions sampled (T8's game has no leaf with exceptions at 18 stones or more, and none at 22), 5 were cut short, all
by best-first proving with maps and all whose map has exceptions; of the 89 counted, best first with maps proved 68
(53 of 56 whose map has none, 15 of 33 whose map has exceptions), depth first with maps 16 (15 and 1), best first
with no maps 6 (6 and 0). No arm refuted a position. Best first with maps proved every position either other arm
proved: 52 more than depth first, 62 more than no maps."""
from __future__ import annotations

import pytest

from harness.floor_bf1 import ARMS, SPEC
from tests.test_c49_bf1_evidence import FILES
from tests.test_c49_z2_evidence import EVIDENCE, _evidence

pytestmark = pytest.mark.skipif(
    not all((EVIDENCE / f).exists() for f in FILES),
    reason="evidence/ is gitignored and these files are not on this machine — restore them to run the proofs")


def _proved(rows, arm, excepted=None):
    return sum(r["arms"][arm]["result"] is True for r in rows if excepted is None or r["excepted"] is excepted)


def test_c49_bf1_best_first_with_maps_proves_68_of_89_and_every_position_the_others_prove():
    rows = _evidence(SPEC["file"])["positions"]
    cut = [r for r in rows if any(r["arms"][arm]["ceiling"] for arm in ARMS)]
    counted = [r for r in rows if r not in cut]
    assert (len(rows), len(cut), len(counted)) == (94, 5, 89)
    assert all(r["excepted"] and r["arms"]["best"]["ceiling"] for r in cut)
    assert [(_proved(counted, a, False), _proved(counted, a, True)) for a in ARMS] == [(53, 15), (15, 1), (6, 0)]
    assert not any(r["arms"][arm]["result"] is False for r in rows for arm in ARMS)
    for other, more in (("depth", 52), ("nomaps", 62)):
        best_only = sum(r["arms"]["best"]["result"] is True and r["arms"][other]["result"] is not True for r in counted)
        other_only = sum(r["arms"][other]["result"] is True and r["arms"]["best"]["result"] is not True for r in counted)
        assert (best_only, other_only) == (more, 0)

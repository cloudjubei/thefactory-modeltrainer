"""Direct tests for harness/guided.py — best-first proving whose unknown positions start from numbers the rule itself
gives, not from one and one: `mobility` (one to prove; to refute, every safe move) and `losses(k)` (to prove, the
lines the empty map loses from the position, stopping at proved positions and at k + 1; to refute, every safe move).
The grader is tests.test_best_first's minimax over tic-tac-toe, which the search never sees."""
from __future__ import annotations

import pytest

from harness.best_first import INF, BestFirst
from harness.composed import check
from harness.guided import Guided, losses, mobility
from harness.self_proof import Prover, failing
from tests.test_best_first import CAP, DEEP, EMPTY, GAME, LEVELS, _facts, _reachable, _ttt, _value

UNKNOWN = [s for s in _reachable() if _facts().safe_moves(s)]


def _charged(prover, s):
    return len(failing(prover.facts, s, {}, LEVELS, None, CAP, stop=prover.proved)["exceptions"])


def _node(guide, s, maps=False, **kwargs):
    search = Guided(Prover(_facts(), LEVELS, CAP, compose=True, **kwargs), guide, maps=maps)
    return search, search._own(s)


def test_mobility_starts_an_unknown_position_at_one_to_prove_and_its_safe_moves_to_refute():
    widths = set()
    for s in UNKNOWN:
        _, node = _node(mobility, s)
        assert (node.pn, node.dn) == (1, len(_facts().safe_moves(s)))
        widths.add(node.dn)
    assert len(widths) > 3


def test_losses_start_at_the_lines_the_empty_map_loses_and_saturate_past_k():
    seen = {"under": 0, "over": 0}
    for s in UNKNOWN:
        search, node = _node(losses(2), s)
        charged = _charged(search.prover, s)
        if not charged:
            continue
        assert node.dn == len(_facts().safe_moves(s))
        assert node.pn == (charged if charged <= 2 else 3)
        seen["under" if charged <= 2 else "over"] += 1
        seen["far"] = seen.get("far", 0) + (charged >= 4)
    assert seen["under"] > 5 and seen["over"] > 5 and seen["far"] > 5


def test_losses_count_no_line_past_a_proved_position():
    s = next(p for p in UNKNOWN if _charged(Prover(_facts(), LEVELS, CAP, compose=True), p) == 2)
    lost = failing(_facts(), s, {}, LEVELS, None, CAP)["exceptions"]
    prover = Prover(_facts(), LEVELS, CAP, compose=True)
    prover.proved[next(iter(lost))] = {"move": 0}
    node = Guided(prover, losses(5), maps=False)._own(s)
    assert node.pn == 1


def test_a_walk_cut_short_counts_as_past_k():
    s = next(p for p in UNKNOWN if 0 < _charged(Prover(_facts(), LEVELS, CAP, compose=True), p) <= 2)
    prover = Prover(_facts(), LEVELS, 2, compose=True)
    node = Guided(prover, losses(5), maps=False)._own(s)
    assert node.pn == 6


def test_proved_and_disproved_positions_keep_their_numbers():
    win_now, lost = _ttt((0, 1), (3, 4)), _ttt((2, 6, 8), (4, 5, 7))
    for guide in (mobility, losses(3)):
        search = Guided(Prover(_facts(), LEVELS, CAP, compose=True), guide)
        assert (search._own(lost).pn, search._own(lost).dn) == (INF, 0)
        proved = Guided(Prover(_facts(), LEVELS, CAP, compose=True), guide)
        proved.prover.proved[GAME.state_key(win_now)] = {"move": 2}
        assert (proved._own(win_now).pn, proved._own(win_now).dn) == (0, INF)


def test_a_move_s_numbers_still_come_from_its_replies():
    search, node = _node(mobility, DEEP)
    search._expand(node)
    for move in node.children:
        if move.children:
            assert move.pn == sum(c.pn for c in move.children) and move.dn == min(c.dn for c in move.children)
    assert node.pn == min(m.pn for m in node.children) and node.dn == sum(m.dn for m in node.children)
    assert any(c.dn > 1 for m in node.children for c in m.children)


@pytest.mark.parametrize("maps", [False, True])
@pytest.mark.parametrize("guide", [mobility, losses(4)], ids=["mobility", "losses"])
def test_every_position_is_proved_exactly_when_its_side_wins_and_each_proof_holds(guide, maps):
    prover = Prover(_facts(), LEVELS, CAP, compose=True)
    for s in _reachable():
        result = Guided(prover, guide, maps=maps).prove(s)
        assert result is (_value(s) == 1)
        if result:
            assert check(_facts(), s, prover.strategy(s), LEVELS, CAP)["won"]


def test_a_guide_changes_the_order_of_the_search():
    plain = BestFirst(Prover(_facts(), LEVELS, CAP, compose=True), maps=False)
    guided = Guided(Prover(_facts(), LEVELS, CAP, compose=True), losses(4), maps=False)
    assert plain.prove(EMPTY) is False and guided.prove(EMPTY) is False
    assert plain.evaluations != guided.evaluations or plain.expansions != guided.expansions

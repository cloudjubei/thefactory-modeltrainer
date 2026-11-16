"""Direct tests for harness/delayed.py — best-first proving that runs a position's leaf step (the empty map, a map
search where the walk is small) only once the search selects it. A new position gets at once only what is free: proved
already, no safe move, or else the guide's starting numbers. The grader is tests.test_best_first's minimax over
tic-tac-toe, which the search never sees."""
from __future__ import annotations

import time

import pytest

from harness.best_first import INF
from harness.composed import check
from harness.delayed import Delayed
from harness.guided import Guided, losses, mobility
from harness.self_proof import Prover
from tests.test_best_first import CAP, DEEP, EMPTY, GAME, LEVELS, LONE, _facts, _reachable, _ttt, _value

FORK = _ttt((0, 1), (2, 3))


def _prover(**kwargs):
    return Prover(_facts(), LEVELS, CAP, compose=True, **kwargs)


def _leaf_steps(search, monkeypatch):
    steps = []
    real = search.prover._leaf

    def counted(state, key):
        steps.append(key)
        return real(state, key)

    monkeypatch.setattr(search.prover, "_leaf", counted)
    return steps


def test_a_new_position_takes_no_leaf_step_and_starts_at_the_guide_s_numbers(monkeypatch):
    search = Delayed(_prover(), mobility)
    steps = _leaf_steps(search, monkeypatch)
    node = search._own(DEEP)
    assert steps == [] and search.evaluations == 0 and node.key in search.pending
    assert (node.pn, node.dn) == (1, len(_facts().safe_moves(DEEP)))
    plain = Delayed(_prover(), None)._own(DEEP)
    assert (plain.pn, plain.dn) == (1, 1)


def test_expanding_a_position_takes_its_own_leaf_step_and_none_for_its_children(monkeypatch):
    search = Delayed(_prover(), mobility)
    steps = _leaf_steps(search, monkeypatch)
    node = search._own(DEEP)
    search._expand(node)
    assert steps == [node.key] and search.evaluations == 1 and node.key not in search.pending
    children = [c for m in node.children for c in m.children]
    assert children and all(c.key in search.pending for c in children if c.pn not in (0, INF))


def test_a_position_its_leaf_step_proves_is_not_expanded(monkeypatch):
    search = Delayed(_prover(), mobility)
    node = search._own(FORK)
    assert node.key in search.pending
    search._expand(node)
    assert (node.pn, node.dn) == (0, INF) and not node.expanded and not node.children
    assert search.prover.proved[GAME.state_key(FORK)] == {"leaf": 0} and search.expansions == 0


def test_proved_and_lost_positions_are_decided_when_reached():
    win_now, lost = _ttt((0, 1), (3, 4)), _ttt((2, 6, 8), (4, 5, 7))
    search = Delayed(_prover(), mobility)
    search.prover.proved[GAME.state_key(win_now)] = {"move": 2}
    for s, numbers in ((win_now, (0, INF)), (lost, (INF, 0))):
        node = search._own(s)
        assert (node.pn, node.dn) == numbers and node.key not in search.pending
    assert search.evaluations == 0


@pytest.mark.parametrize("maps", [False, True])
@pytest.mark.parametrize("guide", [None, mobility, losses(4)], ids=["none", "mobility", "losses"])
def test_every_position_is_proved_exactly_when_its_side_wins_and_each_proof_holds(guide, maps):
    prover = _prover()
    for s in _reachable():
        result = Delayed(prover, guide, maps=maps).prove(s)
        assert result is (_value(s) == 1)
        if result:
            assert check(_facts(), s, prover.strategy(s), LEVELS, CAP)["won"]


def test_the_budget_counts_leaf_steps():
    full = Delayed(_prover(), mobility)
    assert full.prove(DEEP) is True and full.evaluations > 2
    for budget in (1, full.evaluations - 1):
        cut = Delayed(_prover(), mobility, max_evaluations=budget)
        assert cut.prove(DEEP) is None and cut.evaluations == budget
    assert Delayed(_prover(), mobility, max_evaluations=full.evaluations).prove(DEEP) is True
    assert Delayed(_prover(), mobility, deadline=time.monotonic() - 1).prove(DEEP) is None


def test_fewer_leaf_steps_than_evaluating_every_new_position(monkeypatch):
    for s in (DEEP, LONE, EMPTY):
        eager, delayed = Guided(_prover(), mobility), Delayed(_prover(), mobility)
        eager_steps, delayed_steps = _leaf_steps(eager, monkeypatch), _leaf_steps(delayed, monkeypatch)
        assert eager.prove(s) is delayed.prove(s)
        assert len(delayed_steps) < len(eager_steps)

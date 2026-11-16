"""Direct tests for harness/fast_facts.py — harness.steady_state's Facts with a game's own `rule_facts` (Connect-4's
bitboards) in place of stepping the game: the same winning moves, safe moves and cells, at every position tried, so
everything built on it decides the same; and Facts' own path wherever the game or the rule's settings need it."""
from __future__ import annotations

import random

import pytest

from games.connect4 import Connect4
from games.tictactoe import TicTacToe
from harness.best_first import BestFirst
from harness.fast_facts import FastFacts
from harness.self_proof import Prover, bounded_search
from harness.steady_state import Facts

GAME = Connect4()
RULE = {"ties": "lowest", "unlevelled": "last"}


def _positions(game, n, seed, plies=(0, 41)):
    """`n` positions from random play, each at a random ply in `plies`, never at the end."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s, stop = game.initial_state(), rng.randint(*plies)
        for _ in range(stop):
            nxt = game.step(s, rng.choice(game.legal_actions(s)))
            if game.is_terminal(nxt):
                break
            s = nxt
        out.append(s)
    return out


def test_connect4_s_rule_facts_are_what_stepping_the_game_finds():
    plain, fast = Facts(GAME, **RULE), FastFacts(GAME, **RULE)
    for s in _positions(GAME, 3000, 1) + _positions(GAME, 1000, 2, plies=(30, 41)):
        assert fast._entry(s) == plain._entry(s)


def test_positions_with_wins_and_threats_are_among_those_tried():
    plain = Facts(GAME, **RULE)
    entries = [plain._entry(s) for s in _positions(GAME, 3000, 1) + _positions(GAME, 1000, 2, plies=(30, 41))]
    legal = [len(GAME.legal_actions(s)) for s in _positions(GAME, 3000, 1) + _positions(GAME, 1000, 2, plies=(30, 41))]
    assert sum(1 for e in entries if e[0]) > 100
    assert sum(1 for e, n in zip(entries, legal) if len(e[3]) < n) > 100
    assert sum(1 for e in entries if not e[3]) > 10


def test_every_question_the_rule_asks_gets_the_same_answer():
    plain, fast = Facts(GAME, **RULE), FastFacts(GAME, **RULE)
    for s in _positions(GAME, 500, 3):
        assert fast.of(s) == plain.of(s) and fast.safe_moves(s) == plain.safe_moves(s)
        assert fast.empty_cells(s) == plain.empty_cells(s)


@pytest.mark.parametrize("settings", [{"safe_depth": 2}, {"forcing": True}, {"order": "tactics"}])
def test_a_rule_setting_the_game_s_facts_do_not_cover_takes_facts_own_path(monkeypatch, settings):
    monkeypatch.setattr(Connect4, "rule_facts", lambda self, state: pytest.fail("used the game's facts"))
    rule = {**RULE, **settings}
    fast, plain = FastFacts(GAME, **rule), Facts(GAME, **rule)
    for s in _positions(GAME, 50, 4):
        assert fast._entry(s) == plain._entry(s)


def test_a_game_without_rule_facts_takes_facts_own_path():
    game = TicTacToe()
    fast, plain = FastFacts(game, **RULE), Facts(game, **RULE)
    for s in _positions(game, 200, 5, plies=(0, 8)):
        assert fast._entry(s) == plain._entry(s)


def test_the_game_s_facts_are_asked_once_a_position_and_forgotten_when_full(monkeypatch):
    asked = []
    real = Connect4.rule_facts

    def counted(self, state):
        asked.append(state)
        return real(self, state)

    monkeypatch.setattr(Connect4, "rule_facts", counted)
    fast = FastFacts(GAME, limit=3, **RULE)
    s = GAME.initial_state()
    fast._entry(s)
    fast._entry(s)
    assert len(asked) == 1
    distinct = list({GAME.state_key(p): p for p in _positions(GAME, 20, 6, plies=(1, 10))}.values())[:5]
    sizes = []
    for p in distinct:
        fast._entry(p)
        sizes.append(len(fast._facts))
    assert sizes == [2, 3, 1, 2, 3] and fast.cleared == 1


def test_the_provers_decide_the_same_with_either():
    positions = [p for p in _positions(GAME, 400, 7, plies=(28, 34)) if Facts(GAME, **RULE).safe_moves(p)][:12]
    for facts_class in (Facts, FastFacts):
        results = []
        for i, s in enumerate(positions):
            facts = facts_class(GAME, **RULE)
            prover = Prover(facts, 8, 50_000, compose=True, search_below=2000, reuse_window=4,
                            search=bounded_search(facts, 8, random.Random(i), 50_000, evaluations=20))
            search = BestFirst(prover, max_evaluations=300)
            results.append((search.prove(s), search.evaluations, sorted(prover.proved.items()), prover.maps))
        if facts_class is Facts:
            expected = results
    assert results == expected and any(r[0] for r in results)

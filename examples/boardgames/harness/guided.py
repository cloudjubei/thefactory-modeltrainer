"""§3.7 — best-first proving guided by the rule, no solver and no learning. harness.best_first starts every unknown
position at one to prove and one to refute, so it cannot tell its moves apart until it has expanded them; near the top
of the game, where no map is found and the proof is a tree of moves, that is where its work goes. Here a guide gives an
unknown position of the side its starting numbers from what the rule already knows: `mobility`, one to prove and its
safe moves to refute (every one must fail); `losses(k)`, as many to prove as the lines the empty map loses from it
(its walk stopping at positions already proved, and given up past k, so it stays cheap), and its safe moves to
refute. Positions proved or disproved keep their numbers, and a move's numbers still come from its replies, so a
proof is the same kind of proof and is checked the same way (harness.composed)."""
from __future__ import annotations

from harness.best_first import INF, BestFirst
from harness.self_proof import failing


def mobility(search: BestFirst, state) -> tuple:
    return 1, len(search.facts.safe_moves(state))


def losses(k: int):
    def guide(search: BestFirst, state) -> tuple:
        prover = search.prover
        walk = failing(search.facts, state, {}, prover.n_levels, None, prover.cap, prover.deadline, limit=k,
                       stop=prover.proved if prover.compose else None)
        lost = len(walk["exceptions"]) if walk["status"] == "ok" else k + 1
        return max(1, lost), len(search.facts.safe_moves(state))
    return guide


class Guided(BestFirst):
    def __init__(self, prover, guide, **kwargs):
        super().__init__(prover, **kwargs)
        self.guide = guide

    def _evaluate(self, node) -> None:
        super()._evaluate(node)
        if node.pn not in (0, INF):
            node.pn, node.dn = self.guide(self, node.state)

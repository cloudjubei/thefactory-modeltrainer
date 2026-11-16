"""§3.7 — best-first proving with delayed evaluation, no solver. harness.best_first evaluates every new position as
it is created: the `Prover`'s leaf step, the empty map and, where the walk is small, a map search. An expansion
creates up to seven moves of seven replies each, most never selected, so near the top of the game most of the work
went on positions the search never looked at again (about 30 leaf steps an expansion). Here a new position gets only
what is free — proved already, or no safe move left — and otherwise the guide's starting numbers (harness.guided; one
and one with none), and waits. Its leaf step runs once the search selects it; if that does not decide it, it is
expanded at once. The budget counts leaf steps. The proofs are the same kind and are checked the same way
(harness.composed)."""
from __future__ import annotations

from harness.best_first import INF, BestFirst
from harness.guided import Guided


class Delayed(Guided):
    def __init__(self, prover, guide, **kwargs):
        super().__init__(prover, guide, **kwargs)
        self.pending: set = set()

    def _evaluate(self, node) -> None:
        if node.key in self.prover.proved:
            node.pn, node.dn = 0, INF
        elif not self.facts.safe_moves(node.state):
            node.pn, node.dn = INF, 0
        else:
            if self.guide is not None:
                node.pn, node.dn = self.guide(self, node.state)
            self.pending.add(node.key)

    def _expand(self, node) -> None:
        if node.key in self.pending:
            self.pending.discard(node.key)
            BestFirst._evaluate(self, node)
            if node.pn == 0:
                return
        super()._expand(node)

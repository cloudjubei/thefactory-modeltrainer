"""§3.7 — harness.steady_state's Facts, with a game's own `rule_facts(state)` in place of stepping the game. Facts
learns a position's winning moves, safe moves and the cells they fill by stepping the game for every move and every
reply, and in a proof's map walks that is most of the time spent (a profile of one 8-stone proof: 2,531 of 3,709
seconds). A game that can answer the same questions directly — Connect-4 from bitboards — offers `rule_facts`;
`FastFacts` uses it wherever the rule's settings ask only that (one-ply safety, no preference for forcing moves, ties
broken by the lowest move), and Facts' own path everywhere else, so the answers, and everything built on them, are
the same. The game's facts are its rules read quickly; nothing in them is about how the game is played well."""
from __future__ import annotations

from harness.steady_state import Facts


class FastFacts(Facts):
    def _entry(self, state) -> tuple:
        rule_facts = getattr(self.game, "rule_facts", None)
        if rule_facts is None or self.safe_depth != 1 or self.forcing or self.order != "lowest":
            return super()._entry(state)
        key = self.game.state_key(state)
        if key not in self._facts:
            wins, safe, cells = rule_facts(state)
            if len(self._facts) >= self.limit:
                self._facts.clear()
                self.cleared += 1
            self._facts[key] = (wins, safe, cells, safe, {})
        return self._facts[key]

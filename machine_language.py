#!/usr/bin/env python3
"""Machine-language discipline — the success-claim ban as a shared invariant.

It bans success-claiming vocabulary from anything the harness
emits automatically: machine output states facts about tests ("cleared the
graduation bar"), never claims about the future. Until 2026-07-16 the ban was
enforced only on `journal_pending.md` blocks (one call site in the research runner);
this module makes it a single shared invariant every machine emitter imports —
research-runner journal blocks, the cleanup backlog, screener commentary — so a new
emitter inherits the ban by importing it, the same pattern as equity_contract.

The ban is asymmetric: "Rejected" against frozen criteria is a fact, not an
over-claim; only success language tempts claiming forward truth.

Two modes:
  assert_machine_language(text)                    strict — the emitter's own
      prose must never contain a banned token, even negated ("not a proven
      edge" is still banned: rephrase, don't negate).
  assert_machine_language(text, allow_quoted=True) quote-aware — spans inside
      '...', "..." or `...` are stripped before checking. For emitters whose
      job is to QUOTE the record (the cleanup backlog quoting a legacy
      'Validated' verdict it is flagging): the machine may quote banned words,
      never speak them.

Selftest: `python3 ~/machine_language.py` (also run by run_tests.py).
"""

from __future__ import annotations

import re

BANNED_MACHINE_WORDS = ("validated", "proven", "this works")

# Matched on WORD BOUNDARIES, not as substrings (2026-09-01). A plain
# `word in text` made "provenance" contain "proven" — which crashed the
# 2026-09-01 research-runner tick outright: test #21's runner-audit finding says
# "Check the run card's provenance.sizing block", that text became a
# `Blocked` verdict's reason, and the runner's journal-write assertion (runner
# not included) raised on it, so a CORRECT verdict was never journaled and the job exited 1.
# The same collision class covers "validated" inside "unvalidated",
# "invalidated" and "revalidated" — words meaning the opposite of the
# claim being banned. Every one is a false FAIL: the guard exists to stop
# the harness over-claiming, and a false FAIL instead destroys honest
# machine output. \s+ keeps the multi-word token robust to line wrapping.
_BANNED_PATTERNS = tuple(
    (word, re.compile(r"\b" + word.replace(" ", r"\s+") + r"\b", re.IGNORECASE))
    for word in BANNED_MACHINE_WORDS
)

# quoted spans are data, not the machine speaking (allow_quoted mode only)
_QUOTED = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"|`[^`\n]*`")


def assert_machine_language(text: str, allow_quoted: bool = False) -> None:
    """Raise ValueError if machine-authored text contains a banned
    success-claim. The error message teaches the fix."""
    checked = _QUOTED.sub("", text) if allow_quoted else text
    for word, pattern in _BANNED_PATTERNS:
        if pattern.search(checked):
            raise ValueError(
                f"machine output contains banned success-claim {word!r} — "
                f"the harness states facts about tests ('cleared the "
                f"graduation bar'), never claims about the future."
                + (" Quoting the record is allowed ('...'/\"...\"/`...`); "
                   "speaking the word is not." if allow_quoted else "")
            )


def _selftest() -> int:
    cases = (
        # (text, allow_quoted, should_raise)
        ("cleared the graduation bar (CI excludes zero)", False, False),
        ("strategy Validated", False, True),
        ("not a proven edge", False, True),          # negation is still banned
        ("this works on SPY", True, True),
        ("Journal test #2 verdict 'Validated' cites no bootstrap CI", True, False),
        ("Journal test #2 verdict 'Validated' — so it is validated", True, True),
        ('flagging "proven" language in the note', True, False),
        ("signal note 'L'Oréal' as_of stale", True, False),  # inner apostrophe
        # Substring collisions — the 2026-09-01 research-runner crash and its class.
        # All four are honest machine output that the pre-fix `word in text`
        # matcher rejected. The first is the exact string that killed the tick.
        ("verdict blocked at gate — G-C: runner audit — runner/ap_T021/UNP.US: "
         "declared in the run config but has ZERO fills. Check the run card's "
         "provenance.sizing block", False, False),
        ("the earlier result is invalidated by the lookahead", False, False),
        ("unvalidated construction — no walk-forward run yet", False, False),
        ("revalidated after the 5-day data refresh", False, False),
        # ...and the true positives those four must not have bought off:
        # the bare words still fire, including inside punctuation and casing.
        ("the provenance block shows it is proven", False, True),
        ("result: VALIDATED.", False, True),
        ("edge (proven) on this window", False, True),
    )
    for text, quoted, should_raise in cases:
        try:
            assert_machine_language(text, allow_quoted=quoted)
            raised = False
        except ValueError:
            raised = True
        if raised != should_raise:
            print(f"FAIL: {text!r} allow_quoted={quoted}: "
                  f"raised={raised}, expected {should_raise}")
            return 1
    print(f"machine_language selftest OK ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())

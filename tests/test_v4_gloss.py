"""v4 Phase 1: scene-tense, parse-based mid-scene thesis gloss detector."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.modern_tells import detect_modern_tells, scene_is_past  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based detector cannot run
    HAVE_SPACY = False

PAST = ("She carried the basket down to the dock and set it on the boards. The ferryman looked at it and "
        "said nothing. Gulls wheeled over the pilings while she waited and counted the coins twice.")


def _gloss(text: str, scene_past: bool | None) -> list[dict]:
    return [h for h in detect_modern_tells(text, "fiction", scene_past=scene_past) if h["rule_id"] == "fiction_thesis_gloss"]


def _scene(*paras: str) -> tuple:
    book = Path(tempfile.mkdtemp()) / "b.md"
    book.write_text("# One\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")
    ms = parse_manuscript(book)
    with contextlib.redirect_stdout(io.StringIO()):
        rep = analyze_manuscript(ms, load_profile("fiction"))
    return ms, rep


class SceneTenseTests(unittest.TestCase):
    def test_scene_is_past_three_way(self) -> None:
        self.assertTrue(scene_is_past([PAST]))
        self.assertFalse(scene_is_past(["She carries the basket. He is there. It is late and she says so. He looks."]))
        self.assertIsNone(scene_is_past(["Rain."]))

    def test_quoted_present_does_not_make_a_scene_present(self) -> None:
        self.assertTrue(scene_is_past([PAST + ' "It is late," he said. "The tide is out. Nobody is coming."']))


@unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
class GlossTests(unittest.TestCase):
    def test_one_sentence_aphorism_paragraph_fires_in_past_scene_only(self) -> None:
        moral = "Grief keeps its own hours in any house that has buried a child."
        self.assertTrue(_gloss(moral, True))
        self.assertTrue(_gloss(moral, True)[0]["strong"])
        self.assertEqual(_gloss(moral, None), [])  # no scene context: needs past narration in the paragraph
        self.assertEqual(_gloss(moral, False), [])

    def test_long_cognitive_frame_and_free_relative(self) -> None:
        self.assertTrue(_gloss("She knew then that loneliness teaches a patience that nobody ever asks to learn "
                               "and nobody ever quite forgets.", True))
        self.assertTrue(_gloss("What salt water teaches a man is the patience of things that cannot be hurried.", True))

    def test_reported_speech_and_past_events_are_not_glosses(self) -> None:
        for s in ("Coffee is a sin, her mother said.", "The doors never opened from the courtyard side.",
                  "Old debts kept him awake that winter."):
            self.assertEqual(_gloss(s, True), [], s)

    def test_named_or_personal_claims_are_narration(self) -> None:
        for s in ("The Registry's word for it is unauthorized, which seems generous.",
                  "People do not make mistakes out loud, but he might have.",
                  "Admiration is not a ground, and the denials went out in the same words."):
            self.assertEqual(_gloss(s, True), [], s)

    def test_concrete_generic_is_weak_and_does_not_queue_alone(self) -> None:
        hits = _gloss("Onions rot in a damp cellar no matter how tight the lid looks.", True)
        self.assertTrue(hits)
        self.assertFalse(hits[0]["strong"])
        ms, rep = _scene(PAST, "Onions rot in a damp cellar no matter how tight the lid looks.", PAST)
        self.assertFalse(rep["paragraphs"][ms.paragraphs[1].id]["is_candidate"])

    def test_abstract_moral_queues_on_its_own_via_analyzer(self) -> None:
        ms, rep = _scene(PAST, "Grief keeps its own hours in any house that has buried a child.", PAST)
        pr = rep["paragraphs"][ms.paragraphs[1].id]
        self.assertTrue(any(f["rule_id"] == "fiction_thesis_gloss" for f in pr["findings"]))
        self.assertTrue(pr["is_candidate"])

    def test_present_tense_book_never_glosses(self) -> None:
        present = ("She carries the basket down to the dock. The ferryman looks at it and says nothing. "
                   "Gulls wheel over the pilings while she waits.")
        ms, rep = _scene(present, "Grief keeps its own hours in any house that has buried a child.", present)
        self.assertFalse(any(f["rule_id"] == "fiction_thesis_gloss"
                             for f in rep["paragraphs"][ms.paragraphs[1].id]["findings"]))


@unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
class PanelR2GlossTests(unittest.TestCase):
    def test_regression_gloss_concrete_description_is_not_strong(self) -> None:
        for s in ("Houses on this coast lean toward the sea, bowed by decades of wind.",
                  "Ships sink in a storm like that one.", "Fences rot where the ground stays wet.",
                  "Instruments go flat in the cold.", "All the lights in the building go out at ten.",
                  "Every window in the building faces the yard."):
            hits = _gloss(s, True)
            self.assertTrue(not hits or hits[0]["strong"] is False, s)
            ms, rep = _scene(PAST, s, PAST)
            self.assertFalse(rep["paragraphs"][ms.paragraphs[1].id]["is_candidate"], s)
        for s in ("Grief keeps its own hours in any house that has buried a child.",
                  "Silence is easy to mistake for peace."):
            self.assertTrue(_gloss(s, True) and _gloss(s, True)[0]["strong"], s)

    def test_regression_gloss_skips_single_quoted_and_continuation_speech(self) -> None:
        for s in ("‘Love is not a thing you can carry up a hill.’",
                  "Grief keeps its own hours in any house that has buried a child.”",
                  "_Grief keeps its own hours in any house that has buried a child._"):
            self.assertEqual(_gloss(s, True), [], s)

    def test_regression_scene_is_past_present_tense_with_participles(self) -> None:
        scene = ["She walks to the window, tired and worried, and opens the shutters. The room smells of damp plaster.",
                 "A wrapped parcel sits on the table. She unwraps it slowly, her fingers cold. Inside lies a folded "
                 "letter, creased and stained.",
                 "The lamps flicker. Rain drums on the tin roof, and a hundred small leaks begin to drip into the "
                 "buckets she has set out. She waits."]
        self.assertFalse(scene_is_past(scene))

    def test_regression_gloss_does_not_parse_ordinary_sentences(self) -> None:
        from unittest import mock
        from smell_engine import modern_tells
        with mock.patch.object(modern_tells, "_gnomic_claim", wraps=modern_tells._gnomic_claim) as spy:
            for s in ("The ferryman takes the rope from her hands.", "Clara keeps the ledger by the stove."):
                _gloss(s, True)
            self.assertEqual(spy.call_count, 0)
            _gloss("Grief keeps its own hours in any house that has buried a child.", True)
            self.assertEqual(spy.call_count, 1)

    def test_regression_gloss_branch_coverage(self) -> None:
        self.assertEqual(_gloss("Her grief keeps its own hours in the house.", True), [])        # poss guard
        self.assertEqual(_gloss("Grief had kept its own hours in that house.", True), [])          # past aux
        self.assertEqual(_gloss("Grief would keep its own hours in that house.", True), [])        # modal
        long = ("Grief keeps its own hours in any house that has buried a child, and those hours run "
                "longer and slower than any clock in the village can measure.")
        self.assertTrue(_gloss(long, True))                                                        # 30-word cap
        self.assertTrue(_gloss("Some people never forget a debt.", True))
        self.assertEqual(_gloss("Some doors never opened from the courtyard side.", True), [])
        self.assertTrue(_gloss("A grudge always outlives the quarrel.", True))                       # a/an + always
        multi_present = "She carries the basket. Grief keeps its own hours in any house that has buried a child."
        self.assertEqual(_gloss(multi_present, False), [])

    def test_regression_ruled_strong_gloss_is_unqueued(self) -> None:
        from smell_engine.state import _apply_ruled_voice
        moral = "Grief keeps its own hours in any house that has buried a child."
        ms, rep = _scene(PAST, moral, PAST)
        pr = rep["paragraphs"][ms.paragraphs[1].id]
        self.assertTrue(pr["is_candidate"])
        _apply_ruled_voice(rep, [{"rule_id": "fiction_thesis_gloss", "phrase": moral}])
        self.assertFalse(pr["is_candidate"])
        self.assertFalse(pr["repeated_shape"])
        self.assertEqual(pr["shape_signal_count"], 0)


if __name__ == "__main__":
    unittest.main()

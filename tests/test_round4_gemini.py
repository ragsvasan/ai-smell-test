"""Round 4 Gemini tests: recall runner schema smoke test + Task C anaphora & unquoted speech."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.run_recall import evaluate_recall, main as recall_main  # noqa: E402
from smell_engine.nlp_utils import dialogue_spans  # noqa: E402
from smell_engine.parser import Paragraph, _sha256, parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript, analyze_paragraph  # noqa: E402


def _para(text: str, pid: str = "ch01:s01:p001") -> Paragraph:
    return Paragraph(
        id=pid,
        chapter_id="ch01",
        scene_id="ch01:s01",
        index_in_scene=0,
        index_global=0,
        file_path="synthetic.md",
        char_start=0,
        char_end=len(text),
        line_start=1,
        line_end=1,
        text=text,
        word_count=len(text.split()),
        content_hash=_sha256(text),
        is_dialogue_heavy=False,
    )


class TestRecallRunnerSmoke(unittest.TestCase):
    """Task B.4 — assert evals/run_recall.py runs and returns expected keys without pinning scores."""

    def test_run_recall_returns_expected_schema_keys(self) -> None:
        result = evaluate_recall()
        self.assertIn("profile", result)
        self.assertIn("ai_scene_count", result)
        self.assertIn("control_scene_count", result)
        self.assertIn("overall", result)
        self.assertIn("per_tell_type", result)
        self.assertIn("no_detector_tell_types", result)
        self.assertIn("controls", result)

        overall = result["overall"]
        for key in (
            "planted_tells",
            "defect_hits",
            "shape_only_hits",
            "detected_total",
            "surfaced_as_candidate",
            "defect_recall",
            "shape_recall",
            "total_recall",
            "candidate_recall",
        ):
            self.assertIn(key, overall)

        self.assertTrue(len(result["per_tell_type"]) > 0)
        for _ttype, entry in result["per_tell_type"].items():
            for key in (
                "planted",
                "defect_hits",
                "shape_hits",
                "shape_only_hits",
                "detected_total",
                "defect_recall",
                "shape_recall",
                "total_recall",
                "has_detector",
            ):
                self.assertIn(key, entry)

        controls = result["controls"]
        for key in (
            "control_scenes",
            "control_paragraphs",
            "candidate_paragraphs",
            "paragraph_candidate_rate",
            "scene_candidate_rate",
        ):
            self.assertIn(key, controls)

        self.assertIsInstance(result["no_detector_tell_types"], list)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = recall_main(["--json"])
        self.assertEqual(rc, 0)
        parsed_cli = json.loads(buf.getvalue())
        self.assertEqual(set(parsed_cli.keys()), set(result.keys()))


class TestAnaphoraPrecision(unittest.TestCase):
    """Task C — deliberate fragment anaphora vs clumsy repeated sentence/scene openers."""

    def setUp(self) -> None:
        self.profile = load_profile("fiction")

    def test_positive_deliberate_fragment_anaphora_not_flagged_as_rpt_or_candidate(self) -> None:
        samples = [
            "Not once. Not in a temper. Not even when the barn roof caved in under wet snow. Not after April. Not before the sale.",
            "No footsteps on the landing. No lamp behind the transom. No answer when Arthur rapped the iron ring.",
            "With no coat on his shoulders. With no receipt in his pocket.",
            "No one moved. No one spoke. No one breathed.",
        ]
        for text in samples:
            rep = analyze_paragraph(_para(text), self.profile)
            codes = {n["code"] for n in rep["structural_notes"]}
            rules = {f["rule_id"] for f in rep["findings"]}
            self.assertNotIn("RPT", codes, f"Deliberate anaphora tripped RPT: {text!r}")
            self.assertNotIn("fiction_staccato_negation", rules, f"Anaphora tripped staccato negation: {text!r}")
            self.assertFalse(rep["is_candidate"], f"Anaphora became CANDIDATE: {text!r}")

    def test_negative_clumsy_full_clause_repeated_openers_still_trip_rpt(self) -> None:
        clumsy = [
            "Suddenly the iron latch rattled in the wind. Suddenly the hallway lamp went dark.",
            "Clara locked the ledger in the drawer. Clara carried the brass key upstairs.",
            "Perhaps the ferry had missed the tide at the bar. Perhaps the captain had anchored off the point.",
            "I walked to the basin. I rinsed the tin cup. I dried my hands. I bolted the door.",
            "Standalone binary negation still fires: Not anger. Exhaustion.",
        ]
        for text in clumsy[:-1]:
            rep = analyze_paragraph(_para(text), self.profile)
            codes = {n["code"] for n in rep["structural_notes"]}
            self.assertIn("RPT", codes, f"Clumsy repeated opener missed RPT: {text!r}")

        staccato = analyze_paragraph(_para("Not anger. Exhaustion."), self.profile)
        self.assertIn("fiction_staccato_negation", {f["rule_id"] for f in staccato["findings"]})

    def test_negative_scene_wide_repeated_opener_tic_is_not_hidden(self) -> None:
        # Three separate paragraphs in one scene overusing the same 'Not ...' anaphora device,
        # plus another scene overusing 'Perhaps' as a paragraph opener across 4 paragraphs.
        scene_anaphora_tic = (
            "# Chapter One\n\n"
            "Not once. Not in winter.\n\n"
            "The kettle cooled on the iron hob beside the salt box.\n\n"
            "Not a word. Not a glance.\n\n"
            "Rain blew hard against the east casement.\n\n"
            "Not by morning. Not by noon.\n"
        )
        scene_para_opener_tic = (
            "# Chapter One\n\n"
            "Perhaps the tide had turned early along the mudflats.\n\n"
            "Perhaps the watchman had forgotten the lantern oil.\n\n"
            "Perhaps the courier had taken the upper ridge road instead.\n\n"
            "Perhaps none of the clerks intended to wait past six.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "s1.md"
            f1.write_text(scene_anaphora_tic, encoding="utf-8")
            ms1 = parse_manuscript(f1)
            rep1 = analyze_manuscript(ms1, self.profile)
            rpt_paras_1 = [
                pr for pr in rep1["paragraphs"].values()
                if any(n["code"] == "RPT" for n in pr["structural_notes"])
            ]
            self.assertEqual(len(rpt_paras_1), 3, "Repeated anaphora tic across 3 paragraphs in a scene must surface RPT")

            f2 = Path(td) / "s2.md"
            f2.write_text(scene_para_opener_tic, encoding="utf-8")
            ms2 = parse_manuscript(f2)
            rep2 = analyze_manuscript(ms2, self.profile)
            rpt_paras_2 = [
                pr for pr in rep2["paragraphs"].values()
                if any(n["code"] == "RPT" for n in pr["structural_notes"])
            ]
            self.assertEqual(len(rpt_paras_2), 4, "Repeated non-closed-class paragraph opener across a scene must surface RPT")


class TestUnquotedSpeechPrecision(unittest.TestCase):
    """Task C — unquoted direct speech/thought recognition vs indirect narration."""

    def setUp(self) -> None:
        self.profile = load_profile("fiction")

    def test_positive_unquoted_speech_spans_trailing_leading_and_interrupted(self) -> None:
        cases = [
            ("I'm tired, he said.", ["I'm tired"]),
            ("Where did you leave the manifest? Clara asked.", ["Where did you leave the manifest?"]),
            ("Not a chance, said Marcus.", ["Not a chance"]),
            ("That cannot be the right key, I thought.", ["That cannot be the right key"]),
            ("I'm done waiting, she said from the doorway.", ["I'm done waiting"]),
            ("He said, I'm tired of counting other people's coal.", ["I'm tired of counting other people's coal."]),
            ("She asked: Why did you bolt the upper shutter?", ["Why did you bolt the upper shutter?"]),
            ("Look, she said, we don't have until midnight.", ["Look", "we don't have until midnight."]),
            ("I'm tired, he said, setting his cup on the drainboard.", ["I'm tired"]),
        ]
        for text, expected in cases:
            spans = dialogue_spans(text)
            got = [text[s:e] for s, e in spans]
            self.assertEqual(got, expected, f"Mismatch on {text!r}")

    def test_positive_narrator_rules_suppressed_in_unquoted_speech_but_typos_kept(self) -> None:
        # Contains narrator tells ('I want to be honest about', 'the kind of ... that', sticky glue words)
        # inside unquoted speech: narrator rules must NOT fire.
        spoken = (
            "I want to be honest about the kind of trouble that we are in if we do not get "
            "out of this harbor before the tide turns on us, he said."
        )
        rep = analyze_paragraph(_para(spoken), self.profile)
        self.assertEqual(rep["findings"], [], f"Narrator rules leaked into unquoted speech: {rep['findings']}")
        self.assertFalse(rep["is_candidate"])

        # Mechanical typos ('the the', 'a hour') inside unquoted speech MUST still fire as defects.
        typo_spoken = "Put the the lantern down for a hour, he said."
        rep_typo = analyze_paragraph(_para(typo_spoken), self.profile)
        typo_rules = {f["rule_id"] for f in rep_typo["findings"]}
        self.assertIn("grammar_doubled_word", typo_rules)
        self.assertIn("grammar_article_mismatch", typo_rules)

    def test_negative_indirect_speech_and_narrator_modifiers_remain_narration(self) -> None:
        negatives = [
            "He said that he was tired of the winter watch.",
            "When the bell rang, he asked if anyone had seen the watchman.",
            "Without looking up, she told me to wait by the gate.",
            "For a long moment, she thought.",
            "Standing by the rain barrel, he wondered.",
            "The bridge was rebuilt in 1924, I think.",
            "After supper, he said nothing.",
        ]
        for text in negatives:
            self.assertEqual(dialogue_spans(text), [], f"Indirect/narrative clause misclassified as speech: {text!r}")

        # A narrator tell inside indirect reported speech MUST still fire!
        indirect_tell = "He said that a wave of dread washed over him in the corridor."
        rep = analyze_paragraph(_para(indirect_tell), self.profile)
        self.assertIn("fiction_purple_imagery", {f["rule_id"] for f in rep["findings"]})


if __name__ == "__main__":
    unittest.main()

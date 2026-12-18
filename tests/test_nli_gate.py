"""v4 Phase 3: NLI layer rules, run against a scripted stand-in model (the real model is optional)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine import nli_gate  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402
from smell_engine.verifier import resolve_llm_action, verify_rewrite  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based checks cannot run
    HAVE_SPACY = False


def P(e: float, n: float, c: float) -> dict[str, float]:
    return {"entailment": e, "neutral": n, "contradiction": c}


class Scripted:
    """Returns a fixed score per (premise, hypothesis) by substring rule; default: mutual entailment."""

    def __init__(self, rules: list[tuple[str, str, dict[str, float]]] | None = None) -> None:
        self.rules = rules or []
        self.calls: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        out = []
        for a, b in pairs:
            self.calls.append((a, b))
            hit = next((sc for pa, pb, sc in self.rules if pa in a and pb in b), None)
            out.append(hit or P(0.95, 0.04, 0.01))
        return out


class _Base(unittest.TestCase):
    TEXT = ("The bells rang until dark over the river.\n\n"
            "Miriam watched the harbor from the wall. The joke amused Dominic, and he laughed at the gate. "
            "She counted the coins twice.\n\nThe lamps went out.")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "b.md"
        self.book.write_text("# One\n\n" + self.TEXT + "\n", encoding="utf-8")
        self.ms = parse_manuscript(self.book)
        self.prof = load_profile("fiction")
        with contextlib.redirect_stdout(io.StringIO()):
            self.rep = analyze_manuscript(self.ms, self.prof)
        self.para = self.ms.paragraphs[1]

    def tearDown(self) -> None:
        nli_gate.set_test_model(None)
        self._tmp.cleanup()

    def _verify(self, item: dict, vb: dict | None = None) -> dict:
        action, text, allow_del, targets = resolve_llm_action(self.para, item)
        with contextlib.redirect_stdout(io.StringIO()):
            return verify_rewrite(self.para, text, self.prof, self.rep, voice_bible=vb, manuscript=self.ms,
                                  allow_delete=allow_del, action=action, target_sentences=targets, llm=True)


class RuleTests(_Base):
    def test_regression_nli1_contradiction_blocks_role_swap_the_word_lists_miss(self) -> None:
        nli_gate.set_test_model(Scripted([("amused Dominic", "resented", P(0.02, 0.18, 0.80))]))
        ver = self._verify({"action": "SURGICAL_REWRITE",
                            "replacements": {"1": "Dominic resented the joke, and he laughed at the gate."}})
        self.assertTrue(any(h.startswith("NLI:") and "contradicts" in h for h in ver["hard_failures"]), ver)

    def test_regression_nli3_unflagged_sentence_must_keep_meaning_both_ways(self) -> None:
        nli_gate.set_test_model(Scripted([("counted the coins twice", "counted the coins", P(0.30, 0.65, 0.05))]))
        ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the coins again."}})
        self.assertTrue(any("meaning changed" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_nli_equivalent_rewrite_passes(self) -> None:
        nli_gate.set_test_model(Scripted())
        ver = self._verify({"action": "SURGICAL_REWRITE",
                            "replacements": {"2": "She counted the coins a second time."}})
        self.assertFalse(any(h.startswith("NLI:") for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_nli_never_runs_on_cut_span(self) -> None:
        m = Scripted()
        nli_gate.set_test_model(m)
        self._verify({"action": "CUT_SPAN", "cut_sentences": [2]})
        self.assertEqual(m.calls, [])

    def test_regression_nli_is_additive_never_waives_deterministic_blocks(self) -> None:
        nli_gate.set_test_model(Scripted())  # the model thinks everything is fine
        ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the 400 coins twice."}})
        self.assertTrue(any(h.startswith("Number(s)") for h in ver["hard_failures"]), ver["hard_failures"])

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_nli2_new_relative_clause_must_follow_from_scene(self) -> None:
        nli_gate.set_test_model(Scripted([("", "Miriam had lost her ship off the winter coast", P(0.05, 0.9, 0.05))]))
        ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {
            "0": "Miriam, who had lost her ship off the winter coast, watched the harbor from the wall."}})
        self.assertTrue(any("adds a clause" in h for h in ver["hard_failures"]), ver["hard_failures"])


class TrimRuleTests(_Base):
    TEXT = ("The bells rang until dark over the river.\n\n"
            "He set the brass weight on the counter, something quiet rearranging itself between them. "
            "She waited by the gate, hat in hand, while the rain came down.\n\nThe lamps went out.")

    def test_regression_nli4_trim_that_loses_meaning_is_blocked_unless_it_cut_a_flagged_span(self) -> None:
        nli_gate.set_test_model(Scripted([("hat in hand", "She waited by the gate while", P(0.30, 0.68, 0.02))]))
        ver = self._verify({"action": "TRIM_CLAUSE", "trims": [{"sentence": 1, "delete_span": ", hat in hand,"}]})
        self.assertTrue(any("no longer follows" in h for h in ver["hard_failures"]), ver["hard_failures"])
        nli_gate.set_test_model(Scripted([("rearranging", "on the counter.", P(0.30, 0.68, 0.02))]))
        rep = self.rep["paragraphs"][self.para.id]
        rep["findings"].append({"rule_id": "fiction_participial_tail", "severity": "structural-soft",
                                "match": "something quiet rearranging itself between them", "start": 0})
        ver = self._verify({"action": "TRIM_CLAUSE", "trims": [
            {"sentence": 0, "delete_span": ", something quiet rearranging itself between them"}]})
        self.assertFalse(any(h.startswith("NLI:") for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_nli4_trim_contradiction_always_blocks(self) -> None:
        nli_gate.set_test_model(Scripted([("hat in hand", "She waited by the gate while", P(0.30, 0.30, 0.40))]))
        ver = self._verify({"action": "TRIM_CLAUSE", "trims": [{"sentence": 1, "delete_span": ", hat in hand,"}]})
        self.assertTrue(any("contradicts" in h for h in ver["hard_failures"]), ver["hard_failures"])


class InstallTests(_Base):
    def test_regression_require_nli_fails_closed_when_model_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": d}):
            nli_gate._MODEL.clear()
            self.assertIsNone(nli_gate.get_model())
            ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the coins again."}},
                               vb={"engine": {"require_nli": True}})
            self.assertTrue(any("NLI check DID NOT RUN" in h for h in ver["hard_failures"]), ver["hard_failures"])
            ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the coins again."}})
            self.assertFalse(any("NLI" in h for h in ver["hard_failures"]))

    def test_regression_nli_verify_ignores_self_signed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": d}):
            root = Path(d)
            (root / "onnx").mkdir()
            for name in nli_gate.MODEL_FILES:  # right sizes, wrong bytes, and a manifest that "vouches" for them
                (root / name).write_bytes(b"x" * nli_gate.PINNED[name][0])
            (root / nli_gate.MANIFEST).write_text(json.dumps({"revision": nli_gate.MODEL_REVISION, "sha256": {
                n: [nli_gate._sha256(root / n), nli_gate.PINNED[n][0]] for n in nli_gate.MODEL_FILES}}))
            self.assertTrue(nli_gate._verify_manifest(root))            # sizes match
            self.assertFalse(nli_gate._verify_manifest(root, full=True))  # digests do not
            self.assertIsNone(nli_gate._verified_bytes(root))
            nli_gate._MODEL.clear()
            self.assertIsNone(nli_gate.get_model())

    def test_regression_nli_install_rejects_digest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": d + "/m"}):
            def fake_download(repo, name, revision, local_dir):  # noqa: ANN001
                path = Path(local_dir) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"tampered")
                return str(path)
            with unittest.mock.patch("huggingface_hub.hf_hub_download", fake_download):
                with self.assertRaises(RuntimeError):
                    nli_gate.install(progress=lambda m: None)
            self.assertFalse((Path(d) / "m" / nli_gate.MANIFEST).exists())
            self.assertFalse(nli_gate.nli_status()["installed"])

    def test_regression_state_config_require_nli_reaches_engine(self) -> None:
        from smell_engine.state import ProjectState
        st = ProjectState(self.book)
        st.dir.mkdir(parents=True, exist_ok=True)
        (st.dir / "config.json").write_text(json.dumps({"require_nli": True}), encoding="utf-8")
        self.assertTrue(st.load_voice_bible()["engine"]["require_nli"])


class PanelNLITests(_Base):
    def test_regression_onnx_predict_keeps_hypothesis_tokens_when_premise_overflows(self) -> None:
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "p": 3, "HYP": 4}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
                                                           special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
        tok.enable_truncation(nli_gate.MAX_TOKENS, strategy="only_first", direction="left")
        fed = {}

        class Sess:
            def run(self, _o, feed):  # noqa: ANN001
                fed.update(feed)
                import numpy as np
                return [np.array([[0.0, 0.0, 1.0]])]
        m = nli_gate._OnnxNLI(Sess(), tok, {0: "contradiction", 1: "neutral", 2: "entailment"}, {"input_ids", "attention_mask"})
        out = m.predict([(" ".join(["p"] * 350), "HYP")])
        self.assertIn(4, list(fed["input_ids"][0]))
        self.assertLessEqual(len(fed["input_ids"][0]), nli_gate.MAX_TOKENS)
        self.assertGreater(out[0]["entailment"], 0.5)

    def test_regression_nli3_applies_when_surgical_rewrite_changes_sentence_count(self) -> None:
        nli_gate.set_test_model(Scripted([("counted the coins twice", "counted the coins again", P(0.30, 0.65, 0.05))]))
        ver = self._verify({"action": "SURGICAL_REWRITE",
                            "replacements": {"2": "She counted the coins again. Then she stopped."}})
        self.assertTrue(any("meaning changed" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_nli1_pivot_collapse_exempt_but_fwd_contradiction_still_blocks(self) -> None:
        from smell_engine.nli_gate import check_nli
        orig = "It wasn't anger, it was fatigue. She left."
        new = "It was fatigue. She left."
        nli_gate.set_test_model(Scripted([("anger", "It was fatigue", P(0.9, 0.05, 0.05)),
                                          ("It was fatigue", "anger", P(0.1, 0.4, 0.5))]))
        r = check_nli(orig, new, "surgical", [0], ["It wasn't anger, it was fatigue"], "")
        self.assertEqual(r["hard"], [])
        nli_gate.set_test_model(Scripted([("anger", "It was fatigue", P(0.4, 0.1, 0.5))]))
        r = check_nli(orig, new, "surgical", [0], ["It wasn't anger, it was fatigue"], "")
        self.assertTrue(r["hard"])

    def test_regression_nli_flagged_spans_exclude_closer_matches(self) -> None:
        m = Scripted([("counted the coins twice", "counted the coins again", P(0.30, 0.65, 0.05))])
        nli_gate.set_test_model(m)
        pr = self.rep["paragraphs"][self.para.id]
        pr["findings"].append({"rule_id": "closer_mic_drop", "category": "closer", "severity": "structural-soft",
                               "match": "She counted the coins twice.", "start": 0})
        ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the coins again."}})
        self.assertTrue(any("meaning changed" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_verify_result_reports_nli_ran_false(self) -> None:
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": d}):
            nli_gate._MODEL.clear()
            ver = self._verify({"action": "SURGICAL_REWRITE", "replacements": {"2": "She counted the coins again."}})
        self.assertIs(ver["nli_ran"], False)
        self.assertTrue(any("NLI" in w for w in ver["warnings"]))

    def test_regression_get_model_failure_is_cached(self) -> None:
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"AI_SMELL_NLI_DIR": d}):
            root = Path(d)
            (root / "onnx").mkdir()
            for name in nli_gate.MODEL_FILES:
                (root / name).write_bytes(b"x" * nli_gate.PINNED[name][0])
            nli_gate._MODEL.clear()
            with unittest.mock.patch.object(nli_gate, "_verified_bytes", wraps=nli_gate._verified_bytes) as spy:
                for _ in range(4):
                    self.assertIsNone(nli_gate.get_model())
            self.assertEqual(spy.call_count, 1)

    def test_regression_require_nli_survives_unreadable_config(self) -> None:
        from smell_engine.state import ProjectState
        st = ProjectState(self.book)
        st.dir.mkdir(parents=True, exist_ok=True)
        (st.dir / "config.json").write_text("{not json", encoding="utf-8")
        self.assertTrue(st.load_voice_bible()["engine"]["require_nli"])

    def test_regression_redteam_without_nli_flag_runs_verify_cases_without_model(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "evals"))
        import run_redteam
        m = Scripted([("", "", P(0.0, 0.0, 1.0))])  # would block everything
        with unittest.mock.patch.object(nli_gate, "get_model", lambda: m):
            res = run_redteam.run()
        self.assertEqual(m.calls, [])
        self.assertEqual(res["controls_passed"], res["controls"])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()

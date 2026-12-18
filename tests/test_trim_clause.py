"""v4 Phase 2: TRIM_CLAUSE — exact clause deletion inside a sentence, zero new words."""
from __future__ import annotations

import contextlib
import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.fidelity import sentence_spans  # noqa: E402
from smell_engine.nlp_utils import dialogue_spans  # noqa: E402
from smell_engine.parser import parse_manuscript  # noqa: E402
from smell_engine.profiles import load_profile  # noqa: E402
from smell_engine.state import ProjectState  # noqa: E402
from smell_engine.static_analyzer import analyze_manuscript  # noqa: E402
from smell_engine.trim import TrimError, heal_trimmed_sentence, is_pure_deletion, resolve_trim_clause  # noqa: E402
from smell_engine.verifier import resolve_llm_action, verify_rewrite  # noqa: E402

try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based checks cannot run
    HAVE_SPACY = False

CLI = [sys.executable, str(REPO_ROOT / "novel_smell.py")]


def _trim(text: str, span: str, sentence: int = 0, **kw) -> str:
    return resolve_trim_clause(text, [{"sentence": sentence, "delete_span": span, **kw}])[0]


class HealTests(unittest.TestCase):
    def test_tail_clause_with_and_without_its_comma(self) -> None:
        t = "He set the brass weight on the counter, something quiet rearranging itself between them. She looked away."
        self.assertEqual(_trim(t, ", something quiet rearranging itself between them"),
                         "He set the brass weight on the counter. She looked away.")
        self.assertEqual(_trim(t, "something quiet rearranging itself between them"),
                         "He set the brass weight on the counter. She looked away.")

    def test_dash_pivot_tail(self) -> None:
        self.assertEqual(_trim("Clara turned the iron key—not out of anger, exactly, but a quiet resolve.",
                               "—not out of anger, exactly, but a quiet resolve"), "Clara turned the iron key.")

    def test_lead_in_clause_recapitalises_and_keeps_opening_quote(self) -> None:
        self.assertEqual(_trim("Before his jaw could tighten by a fraction, he set the brass weight down.",
                               "Before his jaw could tighten by a fraction,"), "He set the brass weight down.")
        self.assertEqual(heal_trimmed_sentence("“", " he set it down.", "Before it all, "), "“He set it down.")

    def test_interrupters_take_both_delimiters(self) -> None:
        for t, span in (("The kettle, which had boiled for an hour, sang on the stove.", ", which had boiled for an hour"),
                        ("The kettle, which had boiled for an hour, sang on the stove.", "which had boiled for an hour"),
                        ("The kettle — which had boiled for an hour — sang on the stove.", "— which had boiled for an hour"),
                        ("The kettle (which had boiled for an hour) sang on the stove.", "(which had boiled for an hour)")):
            self.assertEqual(_trim(t, span), "The kettle sang on the stove.", span)

    def test_mixed_delimiters_keep_the_one_that_introduces_what_follows(self) -> None:
        self.assertEqual(_trim("He waited by the gate, hat crushed in both hands — and then he left.",
                               "hat crushed in both hands"), "He waited by the gate — and then he left.")

    def test_only_named_sentence_changes_byte_for_byte(self) -> None:
        t = "One  two three.  The kettle, which had boiled for an hour, sang on the stove.\tLast one here."
        out = _trim(t, ", which had boiled for an hour", sentence=1)
        self.assertTrue(out.startswith("One  two three.  "))
        self.assertTrue(out.endswith("sang on the stove.\tLast one here."))


class RejectionTests(unittest.TestCase):
    T = "He waited by the old gate, hat in hand, while the rain came down on the yard."

    def _err(self, text: str, trims: object, needle: str) -> None:
        with self.assertRaises(TrimError) as cm:
            resolve_trim_clause(text, trims)  # type: ignore[arg-type]
        self.assertIn(needle, str(cm.exception))

    def test_regression_trim_rejects_malformed_items(self) -> None:
        self._err(self.T, [], "trims")
        self._err(self.T, [{"sentence": 3, "delete_span": "hat in hand"}], "index")
        self._err(self.T, [{"sentence": 0, "delete_span": "hat in glove"}], "not verbatim")
        self._err(self.T, [{"sentence": 0, "delete_span": "  "}], "exact text")

    def test_regression_trim_ambiguous_span_needs_occurrence(self) -> None:
        t = "She said it twice, under her breath, and then again, under her breath, by the door."
        self._err(t, [{"sentence": 0, "delete_span": ", under her breath"}], "occurrence")
        self.assertEqual(_trim(t, ", under her breath", occurrence=1),
                         "She said it twice, under her breath, and then again by the door.")
        self._err(t, [{"sentence": 0, "delete_span": ", under her breath", "occurrence": 5}], "occurrence")

    def test_regression_trim_rejects_bare_operators_short_spans_and_word_splits(self) -> None:
        self._err("He did not take the money from the drawer.", [{"sentence": 0, "delete_span": "not take"}], "too short")
        self._err("He left the house before, not after, the bell rang twice.",
                  [{"sentence": 0, "delete_span": ", not after,"}], "bare negator")
        self._err(self.T, [{"sentence": 0, "delete_span": "ate, hat in hand"}], "through a word")

    def test_regression_trim_never_touches_quoted_speech(self) -> None:
        self._err("“Before his jaw could tighten, he set it down,” she said, turning toward the window.",
                  [{"sentence": 0, "delete_span": "Before his jaw could tighten,"}], "quoted speech")

    def test_regression_trim_rejects_overlap_and_gutting(self) -> None:
        self._err(self.T, [{"sentence": 0, "delete_span": ", hat in hand"},
                           {"sentence": 0, "delete_span": "hat in hand,"}], "overlaps")
        self._err("Rain, rain on the old tin roof again, fell.",
                  [{"sentence": 0, "delete_span": ", rain on the old tin roof again"}], "leaves")

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_trim_rejects_non_clause_spans(self) -> None:
        self._err("He walked to the door and then he left the house.",
                  [{"sentence": 0, "delete_span": "walked to the door and then"}], "not a clause")

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_trim_accepts_unpunctuated_constituent(self) -> None:
        self.assertEqual(_trim("She set the cup down with a kind of tired finality and went upstairs.",
                               "with a kind of tired finality"), "She set the cup down and went upstairs.")

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_trim_must_leave_a_finite_verb(self) -> None:
        self._err("Walking slowly down the long hall, she paused.", [{"sentence": 0, "delete_span": ", she paused"}],
                  "finite verb")


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.book = Path(self._tmp.name) / "book.md"
        self.book.write_text(
            "# Chapter One\n\nThe bells rang until dark over the river.\n\n"
            "He set the brass weight on the counter, something quiet rearranging itself between them. "
            "She counted the coins twice. He did not, in the end, take the money.\n\nThe lamps went out.\n",
            encoding="utf-8")
        self.ms = parse_manuscript(self.book)
        self.prof = load_profile("fiction")
        with contextlib.redirect_stdout(io.StringIO()):
            self.rep = analyze_manuscript(self.ms, self.prof)
        self.para = self.ms.paragraphs[1]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _verify(self, item: dict) -> dict:
        action, text, allow_del, targets = resolve_llm_action(self.para, item)
        self.assertEqual(action, "trim_clause")
        with contextlib.redirect_stdout(io.StringIO()):
            return verify_rewrite(self.para, text, self.prof, self.rep, manuscript=self.ms, allow_delete=allow_del,
                                  action=action, target_sentences=targets, llm=True)

    def test_regression_trim_clause_tail_passes_gate(self) -> None:
        ver = self._verify({"action": "TRIM_CLAUSE",
                            "trims": [{"sentence": 0, "delete_span": ", something quiet rearranging itself between them"}]})
        self.assertTrue(ver["passed"], ver["hard_failures"])

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_exploit_trim_clause_dropping_negation_is_blocked_by_gate(self) -> None:
        # rejected at resolution (half-bounded span); were it resolved, the gate blocks the lost "not"
        with self.assertRaises(ValueError):
            resolve_llm_action(self.para, {"action": "TRIM_CLAUSE",
                                           "trims": [{"sentence": 2, "delete_span": "not, in the end,"}]})
        forged = self.para.text.replace("did not, in the end, take", "did, in the end, take")
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(self.para, forged, self.prof, self.rep, manuscript=self.ms, action="trim_clause",
                                 target_sentences=[2], llm=True)
        self.assertFalse(ver["passed"])

    def test_exploit_trim_clause_dropping_a_name_or_number_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            book = Path(d) / "b.md"
            book.write_text("# One\n\nThe bells rang until dark.\n\nHe set the weight down on the bench, Clara "
                            "watching from the door with 40 coins. She said nothing.\n\nThe lamps went out.\n",
                            encoding="utf-8")
            ms = parse_manuscript(book)
            with contextlib.redirect_stdout(io.StringIO()):
                rep = analyze_manuscript(ms, self.prof)
            para = ms.paragraphs[1]
            action, text, _d, targets = resolve_llm_action(para, {"action": "TRIM_CLAUSE", "trims": [
                {"sentence": 0, "delete_span": ", Clara watching from the door with 40 coins"}]})
            with contextlib.redirect_stdout(io.StringIO()):
                ver = verify_rewrite(para, text, self.prof, rep, manuscript=ms, action=action,
                                     target_sentences=targets, llm=True)
            self.assertFalse(ver["passed"])
            self.assertTrue(any(h.startswith(("Name(s) dropped", "Number(s) dropped")) for h in ver["hard_failures"]),
                            ver["hard_failures"])

    def test_exploit_trim_clause_record_with_added_words_is_blocked(self) -> None:
        forged = self.para.text.replace(", something quiet rearranging itself between them", " gently")
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(self.para, forged, self.prof, self.rep, manuscript=self.ms, action="trim_clause",
                                 target_sentences=[0], llm=True)
        self.assertTrue(any("TRIM_CLAUSE" in h for h in ver["hard_failures"]), ver["hard_failures"])

    def test_exploit_trim_clause_record_touching_other_sentence_is_blocked(self) -> None:
        forged = self.para.text.replace(", something quiet rearranging itself between them", "").replace(" twice", "")
        with contextlib.redirect_stdout(io.StringIO()):
            ver = verify_rewrite(self.para, forged, self.prof, self.rep, manuscript=self.ms, action="trim_clause",
                                 target_sentences=[0], llm=True)
        self.assertTrue(any("outside the declared targets" in h for h in ver["hard_failures"]), ver["hard_failures"])


class CliTests(unittest.TestCase):
    def test_regression_submit_trim_clause_then_accept_applies_to_disk(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            book = Path(d) / "book.md"
            book.write_text("# Chapter One\n\nThe bells rang until dark over the river.\n\n"
                            "He set the brass weight on the counter, something quiet rearranging itself between them. "
                            "She counted the coins twice.\n\nThe lamps went out.\n", encoding="utf-8")
            run = lambda *a: subprocess.run([*CLI, *a], capture_output=True, text=True, cwd=str(REPO_ROOT))  # noqa: E731
            self.assertEqual(run("scan", str(book), "--profile", "fiction").returncode, 0)
            para = parse_manuscript(book).paragraphs[1]
            f = Path(d) / "rw.json"
            f.write_text(json.dumps({"scene_ids": ["ch01:s01"], "rewrites": [{
                "paragraph_id": para.id, "original_hash": para.content_hash, "action": "TRIM_CLAUSE",
                "trims": [{"sentence": 0, "delete_span": ", something quiet rearranging itself between them"}],
                "rules_applied": ["ED-01"]}]}), encoding="utf-8")
            res = json.loads(run("submit-rewrites", str(book), "--input", str(f)).stdout)
            self.assertEqual(res["verified"], 1, res)
            rec = ProjectState(book).load_rewrites()[para.id]
            self.assertEqual(rec["action"], "trim_clause")
            self.assertEqual(rec["proposed_text"],
                             "He set the brass weight on the counter. She counted the coins twice.")
            out = run("decide", str(book), "--id", para.id, "--action", "accept", "--apply")
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn("He set the brass weight on the counter. She counted the coins twice.",
                          book.read_text(encoding="utf-8"))


class FuzzTests(unittest.TestCase):
    def test_regression_random_trims_never_add_words_or_touch_speech_or_other_sentences(self) -> None:
        rng = random.Random(0)
        texts = [
            "He set the weight down, something quiet shifting between them, and left. “Stay,” she said, not looking up. "
            "The rain — thin, steady, cold — went on all night; nobody slept.",
            "Before the bell, before the gate closed, Clara counted the coins (all of them) twice. She said, “Again,” "
            "and he did, slowly, with a kind of tired care.",
        ]
        accepted = 0
        for _ in range(1000):
            text = rng.choice(texts)
            spans = sentence_spans(text)
            i = rng.randrange(len(spans))
            sent = spans[i][2]
            a = rng.randrange(len(sent))
            b = rng.randrange(a + 1, len(sent) + 1)
            try:
                out, touched = resolve_trim_clause(text, [{"sentence": i, "delete_span": sent[a:b]}])
            except TrimError:
                continue
            accepted += 1
            self.assertTrue(is_pure_deletion(text, out), (sent[a:b], out))
            self.assertEqual(touched, [i])
            for s, e in dialogue_spans(text, include_unquoted=False):
                self.assertIn(text[s:e], out)
            for j, (_s, _e, other) in enumerate(spans):
                if j != i:
                    self.assertIn(other, out)
        self.assertGreater(accepted, 10)


class PanelTrimTests(unittest.TestCase):
    def _err(self, text: str, span: str, needle: str = "") -> None:
        with self.assertRaises(TrimError) as cm:
            resolve_trim_clause(text, [{"sentence": 0, "delete_span": span}])
        self.assertIn(needle, str(cm.exception))

    def test_regression_trim_rejects_half_bounded_and_dangling_spans(self) -> None:
        self._err("He set the weight down, something quiet shifting between them, and left the room, his hands "
                  "shaking slightly, before the bell.", "left the room, his hands shaking slightly, before the bell")
        self._err("She waited, hat in hand, by the gate, while the rain came down; the yard filled, quietly, with water.",
                  "gate, while the rain came down; the yard filled, quietly, with water")
        self._err("He no longer, in any sense that mattered, loved the house by the river.",
                  "no longer, in any sense that mattered,")
        self._err("Slowly, she took the weight from the table and set it down.", "she took the weight from the")
        self.assertEqual(_trim("He set the brass weight on the counter, something quiet rearranging itself between them.",
                               ", something quiet rearranging itself between them"), "He set the brass weight on the counter.")

    def test_exploit_trim_clause_dropping_exception_or_condition_clause_is_rejected(self) -> None:
        for t, span in (("He never opened the door except when the dog was barking loudly.", "except when the dog was barking loudly"),
                        ("He will not forgive her, not until she begs for it.", ", not until she begs for it"),
                        ("He would speak if she asked him to, and not before then.", "if she asked him to"),
                        ("The money was hers only if she stayed in the house.", "only if she stayed in the house"),
                        ("He did not leave until she came back.", "until she came back")):
            self._err(t, span)

    def test_regression_heal_seams(self) -> None:
        out = _trim('He waited by the gate, hat in hand, "Stay," she said to him slowly.', ", hat in hand,")
        self.assertIn('gate, "Stay,"', out)
        self.assertEqual(_trim("He waited by the gate; hat in hand; he left the yard.", "hat in hand;"),
                         "He waited by the gate; he left the yard.")
        self.assertEqual(_trim("When he arrived, tired and wet, she left the house.", "tired and wet,"),
                         "When he arrived, she left the house.")
        self.assertEqual(_trim("…And then, hat in hand, he left the yard at last.", ", hat in hand,"),
                         "…And then he left the yard at last.")
        self.assertEqual(_trim("He waited by the gate; hat in hand, he left the yard.", "hat in hand,"),
                         "He waited by the gate; he left the yard.")

    def test_regression_lead_cut_capitalisation(self) -> None:
        self.assertEqual(_trim("Before dawn broke over the hills, 40 men came down to the river and waited.",
                               "Before dawn broke over the hills,"), "40 men came down to the river and waited.")
        self.assertEqual(_trim("In the end, after all of it, iPhone sales rose and fell all year long.",
                               "In the end, after all of it,"), "iPhone sales rose and fell all year long.")
        self._err("After a long while, “stay here,” she whispered to him slowly.", "After a long while,")

    def test_regression_trim_keeps_delimiters_balanced_and_hyphenated_words_whole(self) -> None:
        self._err("He waited (hat in hand, a lean man) and left the yard by the gate.", "(hat in hand,")
        self._err("He waited by the gate (hat in hand, a lean man) and left.", "hat in hand, a lean man")
        self._err("She was a well-known woman in that town, tired and old.", "known woman in that town,")

    def test_regression_is_pure_deletion_unit(self) -> None:
        self.assertFalse(is_pure_deletion("He left the house.", "He 左 left the house."))
        self.assertFalse(is_pure_deletion("a b c", "c a"))
        self.assertFalse(is_pure_deletion("Clara left.", "clara left."))
        self.assertFalse(is_pure_deletion("He left.", "He naïvely left."))
        self.assertTrue(is_pure_deletion("Before it, he left.", "He left."))
        self.assertTrue(is_pure_deletion("He left the house slowly.", "He left the house."))

    def test_regression_two_trims_same_sentence_and_across_sentences(self) -> None:
        t = "He set the weight down, something quiet shifting between them, and left the room, his hands shaking slightly."
        out, touched = resolve_trim_clause(t, [{"sentence": 0, "delete_span": ", something quiet shifting between them,"},
                                               {"sentence": 0, "delete_span": ", his hands shaking slightly"}])
        self.assertEqual(out, "He set the weight down and left the room.")
        t2 = t + " She counted the coins, slowly and with a kind of care, and put them away."
        out, touched = resolve_trim_clause(t2, [{"sentence": 0, "delete_span": ", his hands shaking slightly"},
                                                {"sentence": 1, "delete_span": ", slowly and with a kind of care,"}])
        self.assertEqual(touched, [0, 1])
        self.assertTrue(out.endswith("She counted the coins and put them away."))

    def test_regression_multi_trim_fuzz_matches_word_sequence(self) -> None:
        rng = random.Random(1)
        t = ("He set the weight down, something quiet shifting between them, and left the room, his hands shaking "
             "slightly, while the rain — thin and cold — went on over the yard.")
        sent = sentence_spans(t)[0][2]
        valid = []
        for a in range(len(sent)):
            for b in range(a + 1, min(len(sent), a + 60) + 1):
                try:
                    resolve_trim_clause(t, [{"sentence": 0, "delete_span": sent[a:b]}])
                except TrimError:
                    continue
                if sent.count(sent[a:b]) == 1:
                    valid.append((a, b))
        self.assertGreater(len(valid), 3)
        for _ in range(300):
            pick = rng.sample(valid, min(len(valid), rng.choice([2, 3])))
            pick.sort()
            if any(x[1] > y[0] for x, y in zip(pick, pick[1:])):
                continue
            try:
                out, _t = resolve_trim_clause(t, [{"sentence": 0, "delete_span": sent[a:b]} for a, b in pick])
            except TrimError:
                continue
            kept = sent
            for a, b in reversed(pick):
                kept = kept[:a] + " " + kept[b:]
            import re as _re
            self.assertEqual([w.lower() for w in _re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", out)],
                             [w.lower() for w in _re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", kept)])


class CloserAndReviewTests(unittest.TestCase):
    def _book(self, d: str, last: str) -> tuple:
        book = Path(d) / "b.md"
        book.write_text("# One\n\nClara and Arthur walked down to the harbor wall at dusk.\n\n"
                        "The rain stopped against the window. The lamps went out one by one along the stone wall. "
                        f"{last}\n", encoding="utf-8")
        ms = parse_manuscript(book)
        prof = load_profile("fiction")
        with contextlib.redirect_stdout(io.StringIO()):
            rep = analyze_manuscript(ms, prof)
        return book, ms, prof, rep

    def test_regression_trim_clause_closer_tail_names_are_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            closer = "Nobody moved in the square, and nothing would ever be the same again for Clara and Arthur."
            book, ms, prof, rep = self._book(d, closer)
            para = ms.paragraphs[-1]
            rep["paragraphs"][para.id]["findings"].append(
                {"category": "closer", "start": para.text.index(closer), "severity": "structural-soft",
                 "match": closer, "rule_id": "closer_thesis_wrap"})
            item = {"action": "TRIM_CLAUSE", "trims": [
                {"sentence": 2, "delete_span": ", and nothing would ever be the same again for Clara and Arthur"}]}
            action, text, _d, targets = resolve_llm_action(para, item)
            with contextlib.redirect_stdout(io.StringIO()):
                ver = verify_rewrite(para, text, prof, rep, manuscript=ms, action=action, target_sentences=targets, llm=True)
            self.assertFalse(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])
            # the same trim without a closer flag drops two names: still a block
            rep["paragraphs"][para.id]["findings"] = [f for f in rep["paragraphs"][para.id]["findings"]
                                                      if f.get("category") != "closer"]
            with contextlib.redirect_stdout(io.StringIO()):
                ver = verify_rewrite(para, text, prof, rep, manuscript=ms, action=action, target_sentences=targets, llm=True)
            self.assertTrue(any(h.startswith("Name(s) dropped") for h in ver["hard_failures"]), ver["hard_failures"])

    def test_regression_review_one_trim_shows_deleted_clause_struck(self) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        import novel_smell
        out = novel_smell._sentence_diff(
            "He set the brass weight on the counter, something quiet rearranging itself between them. She left.",
            "He set the brass weight on the counter. She left.")
        joined = "\n".join(out)
        self.assertIn("~~counter, something quiet rearranging itself between them.~~ **counter.**", joined)


class PanelR2TrimTests(unittest.TestCase):
    def _err(self, text: str, span: str) -> None:
        with self.assertRaises(TrimError, msg=(text, span)):
            resolve_trim_clause(text, [{"sentence": 0, "delete_span": span}])

    def test_exploit_trim_clause_dropping_limit_clause_behind_conjunction_or_exception_word_is_rejected(self) -> None:
        for t, span in (
            ("He would forgive her, and only if he apologised first to the whole family.", ", and only if he apologised first to the whole family"),
            ("They would sail, but only if it stopped raining by noon on Friday.", ", but only if it stopped raining by noon on Friday"),
            ("He would not sign, and not until his lawyer arrived from the city.", ", and not until his lawyer arrived from the city"),
            ("Everyone came to the funeral, apart from the priest and his brother.", ", apart from the priest and his brother"),
            ("Nobody spoke to her, other than the priest who buried her husband.", ", other than the priest who buried her husband"),
            ("She would stay in the house, not while her mother lived in it.", ", not while her mother lived in it"),
            ("He would not leave the room while the lamp still burned on the table.", "while the lamp still burned on the table"),
        ):
            self._err(t, span)

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_trim_rejects_dangling_determiner_and_doubled_conjunction_seams(self) -> None:
        self._err("The lamp, a cheap tin thing with a cracked chimney, threw a yellow circle on the table.",
                  " cheap tin thing with a cracked chimney")
        self._err("He never spoke of the war, not to her and not to anyone, and she never asked.",
                  "war, not to her and not to anyone")
        self._err("Before the war, before the fire, before the long winter that took her sister, the house had been loud.",
                  " fire, before the long winter that took her sister")

    @unittest.skipUnless(HAVE_SPACY, "needs spaCy en_core_web_sm")
    def test_regression_trim_must_leave_a_main_clause(self) -> None:
        self._err("The woman, who had walked all night, left the house at dawn.", ", left the house at dawn")
        self._err("Because the bridge had fallen, the town waited, and the river kept rising.",
                  ", the town waited, and the river kept rising")
        self.assertEqual(_trim("When he arrived, tired from the road, the lamps were lit and the table was set.",
                               ", tired from the road"), "When he arrived, the lamps were lit and the table was set.")

    def test_regression_trim_span_including_terminal_mark_or_series_comma(self) -> None:
        out = _trim("He set the brass weight on the counter, something quiet rearranging itself between them. "
                    "She counted the coins twice.", ", something quiet rearranging itself between them.")
        self.assertEqual(out, "He set the brass weight on the counter. She counted the coins twice.")
        self.assertEqual(_trim("She read the letter (twice, slowly), folded it, and put it in the drawer.",
                               "(twice, slowly),"), "She read the letter, folded it, and put it in the drawer.")

    def test_regression_trim_keeps_unchanged_pronoun_or_particle_ending(self) -> None:
        self.assertEqual(_trim("He waited by the gate — hat in hand — and said nothing at all to her.", "— hat in hand —"),
                         "He waited by the gate and said nothing at all to her.")

    def test_regression_trim_inside_valid_clause_in_quote_is_locked(self) -> None:
        self._err("“He set it down, hat in hand, and left,” she said to the constable.", ", hat in hand,")

    def test_regression_trim_scope_opener_under_negation_rejected(self) -> None:
        self._err("He did not go to the market, because the road was closed.", ", because the road was closed")


if __name__ == "__main__":
    unittest.main()

"""Round 4: fixes for the misses found by Gemini's blind red-team (evals/redteam_gemini.json).

Every case enters at the public gate (check_fidelity, strict=True as for LLM rewrites) and asserts
the specific check fired; legitimate edits assert nothing blocks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smell_engine.fidelity import check_fidelity  # noqa: E402


def _hard(a: str, b: str) -> list[str]:
    return check_fidelity(a, b, a, strict=True, require_spacy=True)["hard"]


def _has(hard: list[str], needle: str) -> bool:
    return any(needle in h for h in hard)


try:
    import spacy  # noqa: F401
    spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception:  # noqa: BLE001 — any import/model failure means the parse-based gate cannot run
    HAVE_SPACY = False


@unittest.skipUnless(HAVE_SPACY, "spaCy + en_core_web_sm required for the parse-based gate")
class OperatorShiftTests(unittest.TestCase):
    def test_regression_near_miss_dropped(self) -> None:
        self.assertTrue(_has(_hard("The ferry nearly struck the piling in the fog.",
                                   "The ferry struck the piling in the fog."), "Meaning changed"))

    def test_regression_modal_swap(self) -> None:
        self.assertTrue(_has(_hard("The key must be in Julian's coat pocket.",
                                   "The key might be in Julian's coat pocket."), "Meaning changed"))

    def test_regression_unrealised_modal_dropped(self) -> None:
        self.assertTrue(_has(_hard("She should have called the police that night.",
                                   "She called the police that night."), "Meaning changed"))

    def test_regression_temporal_order_swap(self) -> None:
        self.assertTrue(_has(_hard("He left after the storm broke over the hills.",
                                   "He left before the storm broke over the hills."), "Meaning changed"))

    def test_regression_time_preposition_swap(self) -> None:
        self.assertTrue(_has(_hard("The courier promised to deliver the deed by Tuesday.",
                                   "The courier promised to deliver the deed on Tuesday."), "Meaning changed"))

    def test_regression_quantifier_swap(self) -> None:
        self.assertTrue(_has(_hard("Some of the windows were broken in the storm.",
                                   "All of the windows were broken in the storm."), "Meaning changed"))

    def test_regression_cause_to_concession(self) -> None:
        self.assertTrue(_has(_hard("She kept the letter because Owen had asked her to.",
                                   "She kept the letter although Owen had asked her to."), "Meaning changed"))

    def test_regression_belief_to_knowledge(self) -> None:
        self.assertTrue(_has(_hard("Elena believed that her brother had lied to the court.",
                                   "Elena knew that her brother had lied to the court."), "Meaning changed"))

    def test_regression_belief_dropped_asserts_fact(self) -> None:
        self.assertTrue(_has(_hard("I guessed she was hiding the letter in the greenhouse.",
                                   "She was hiding the letter in the greenhouse."), "Meaning changed"))

    def test_regression_few_to_a_few_is_negation(self) -> None:
        self.assertTrue(_has(_hard("Few passengers noticed the smoke under the hatch.",
                                   "A few passengers noticed the smoke under the hatch."), "Negation changed"))


@unittest.skipUnless(HAVE_SPACY, "spaCy required")
class ImplicitNegationTests(unittest.TestCase):
    def test_regression_too_to_flip(self) -> None:
        self.assertTrue(_has(_hard("She was too exhausted to climb the lighthouse stairs.",
                                   "Exhausted, she climbed the lighthouse stairs."), "Negation changed"))

    def test_regression_anything_but_flip(self) -> None:
        self.assertTrue(_has(_hard("Her reply at the threshold was anything but friendly.",
                                   "Her reply at the threshold was friendly."), "Negation changed"))

    def test_regression_barely_dropped(self) -> None:
        self.assertTrue(_has(_hard("She barely made the last train home.",
                                   "She made the last train home."), "Negation changed"))


@unittest.skipUnless(HAVE_SPACY, "spaCy required")
class WhoAndWhatTests(unittest.TestCase):
    def test_regression_possessive_pronoun_swap(self) -> None:
        self.assertTrue(_has(_hard("Clara burned his passport in the stove while Julian watched.",
                                   "Clara burned her passport in the stove while Julian watched."), "pronoun was swapped"))

    def test_regression_reflexive_swap(self) -> None:
        self.assertTrue(_has(_hard("Julian blamed himself for the wreck at the jetty.",
                                   "Julian blamed him for the wreck at the jetty."), "pronoun was swapped"))

    def test_regression_beat_moved_across_quote(self) -> None:
        hard = _hard('Owen closed the register. "Count it again." Lydia did not move.',
                     'Owen closed the register. Lydia did not move. "Count it again."')
        self.assertTrue(_has(hard, "Speaker attribution changed"))

    def test_regression_appositive_description_invented(self) -> None:
        self.assertTrue(_has(_hard("Arthur reached for his loupe as clocks ticked along the shelves.",
                                   "Arthur, the retired surgeon, reached for his loupe as clocks ticked along the shelves."),
                             "Description attached"))

    def test_regression_hyphenated_spelled_number(self) -> None:
        self.assertTrue(_has(_hard("Arthur reached for his loupe.", "Arthur, sixty-two, reached for his loupe."),
                             "Number(s) not in"))

    def test_regression_single_sentence_tense_flip(self) -> None:
        a = "The pendulum swung inside the case. Julian wound the strike train. Arthur blew out the lamp and bolted the shutter."
        b = "The pendulum swung inside the case. Julian wound the strike train. Arthur blows out the lamp and bolts the shutter."
        self.assertTrue(_has(_hard(a, b), "Tense drift"))


@unittest.skipUnless(HAVE_SPACY, "spaCy required")
class LegitimateEditTests(unittest.TestCase):
    """De-AI edits the new checks must not block."""

    CASES = [
        ("He answered without missing a beat and closed the ledger.", "He answered at once and closed the ledger."),
        ("She was not displeased with the magistrate's ruling.", "She was pleased with the magistrate's ruling."),
        ('"Leave the keys on the hook," Julian whispered softly.', '"Leave the keys on the hook," Julian said.'),
        ("She could see the lights of the harbor blinking in the fog.", "The harbor lights blinked in the fog."),
        ("He would walk to the harbor every morning before dawn, a ritual he never questioned.",
         "Every morning before dawn he walked to the harbor."),
        ("I think that maybe, just maybe, he was right.", "Maybe he was right."),
        ("Julian had never once, in all his years, missed a delivery.", "Julian had never missed a delivery."),
        ("It wasn't until the next morning that she noticed the stain.", "She noticed the stain the next morning."),
        ("They had all known, on some level, that this day would come.", "They had all known this day would come."),
        ("Owen locked the door because he was afraid, his breath catching in his throat.",
         "Owen locked the door because he was afraid."),
        ("Clara, his sister, poured the tea.", "Clara poured the tea."),
        # defense round 4: filter words, restructured clauses, non-negating "far from"/"too",
        # "not unkindly", hyphen idioms, curly-apostrophe idioms, moved dialogue tags
        ("She felt the boat lurch beneath her feet.", "The boat lurched beneath her feet."),
        ("He sensed the room go quiet around him.", "The room went quiet around him."),
        ("She felt her heart pounding against her ribs.", "Her heart pounded against her ribs."),
        ("She took the umbrella because it was raining hard.", "It was raining hard, so she took the umbrella."),
        ("It was raining hard, so she took the umbrella.", "She took the umbrella because it was raining hard."),
        ("Although the night was cold, Lena stayed on the porch.", "The night was cold, but Lena stayed on the porch."),
        ("Most of the boats had already gone out by the time Lena reached the dock.",
         "Most boats had already gone out by the time Lena reached the dock."),
        ("The inn stood far from the road, hidden by the pines.", "The inn stood away from the road, hidden by the pines."),
        ("She was far from home when the storm broke.", "She was away from home when the storm broke."),
        ("Julian had too much to carry and the stairs were steep.", "Julian had a heavy load to carry and the stairs were steep."),
        ("He laughed, not unkindly.", "He laughed."),
        ("He never once raised his voice.", "He never raised his voice."),
        ("He wore a second-hand coat with a torn pocket.", "He wore a used coat with a torn pocket."),
        ("It was first-rate work, and the clockmaker knew it.", "It was excellent work, and the clockmaker knew it."),
        ("He couldn’t help but notice the stain on the carpet.", "He noticed the stain on the carpet."),
        ('"The keys are on the hook!" Lydia said. Owen nodded.', 'Lydia said, "The keys are on the hook!" Owen nodded.'),
    ]

    def test_regression_legitimate_edits_pass(self) -> None:
        for a, b in self.CASES:
            with self.subTest(a=a):
                self.assertEqual(_hard(a, b), [])


@unittest.skipUnless(HAVE_SPACY, "spaCy required")
class DefenseRound4BypassTests(unittest.TestCase):
    def test_regression_frequency_and_scalar_operators(self) -> None:
        for a, b in (("She always locked the door at night.", "She sometimes locked the door at night."),
                     ("He had at most three visitors that winter.", "He had at least three visitors that winter."),
                     ("She only nodded and left the room.", "She nodded and left the room.")):
            with self.subTest(a=a):
                self.assertTrue(_has(_hard(a, b), "Meaning changed"), _hard(a, b))

    def test_regression_not_only_to_only(self) -> None:
        self.assertTrue(_hard("He was not only a thief.", "He was only a thief."))

    def test_regression_litotes_double_flip_blocked(self) -> None:
        self.assertTrue(_has(_hard("She did not leave, though she was unhappy.", "She left, though she was happy."),
                             "Negation changed"))

    def test_regression_hedge_elsewhere_does_not_excuse_belief_cut(self) -> None:
        self.assertTrue(_has(_hard("I suspected that he had stolen the ring, and perhaps she knew.",
                                   "He had stolen the ring, and perhaps she knew."), "Meaning changed"))

    def test_regression_no_quote_message_without_quotes(self) -> None:
        hard = _hard("Although she was tired, Lena kept walking along the shore.",
                     "Lena was tired, but she kept walking along the shore.")
        self.assertFalse(any("quoted line" in h for h in hard), hard)


@unittest.skipUnless(HAVE_SPACY, "spaCy required")
class GeminiRedTeamGateTests(unittest.TestCase):
    def test_regression_gemini_redteam_floor(self) -> None:
        sys.path.insert(0, str(ROOT / "evals"))
        from run_redteam import run  # type: ignore[import-not-found]

        res = run(ROOT / "evals" / "redteam_gemini.json")
        self.assertEqual(res["controls_passed"], res["controls"])
        self.assertGreaterEqual(res["caught"], 46)
        res0 = run()
        self.assertEqual((res0["caught"], res0["controls_passed"]), (res0["adversarial"], res0["controls"]))


if __name__ == "__main__":
    unittest.main()

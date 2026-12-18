"""v4 Phase 4b: book-relative voice outlier signal."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from smell_engine.static_analyzer import recompute_candidate  # noqa: E402
from smell_engine.stylometry import OUTLIER_Z, apply_outliers, paragraph_features, score_book  # noqa: E402

WORDS = "the boat dock rope gull tide salt net crate bench lamp door yard rain coat key cup table road hill".split()


def _human(rng: random.Random) -> str:
    sents = []
    for _ in range(rng.randint(4, 7)):
        n = rng.choice([3, 4, 6, 9, 14, 21, 27])
        sents.append(" ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + ".")
    return " ".join(sents)


MACHINE = ("Something like grief settled over the kitchen, almost a quiet understanding between them now. "
           "The silence carried a weight of resolve, perhaps the beginning of real acceptance. "
           "Their distance felt like tension, somehow softening into fragile vulnerability and trust. "
           "Perhaps the longing was a kind of connection, almost a shared and gentle peace. "
           "Somehow the regret felt like relief, a sort of warmth returning to the room.")
SHIP = ("The station master walked the length of the platform past the battleship models in their glass "
        "cases, the questions from the ferry passengers, the sentence painted over the ticket window, the "
        "distance markers nailed to every post. He checked the lighthouse schedule and locked the government "
        "office and went down the steps to the harbor where the equipment sheds stood in a row.")


class StylometryTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(7)
        self.texts = {f"p{i}": _human(rng) for i in range(60)}

    def test_features_skip_short_and_dialogue_heavy_paragraphs(self) -> None:
        self.assertIsNone(paragraph_features("Too short to judge."))
        talk = '"' + " ".join(["word"] * 50) + '," she said. He nodded once at the door and left it there.'
        self.assertIsNone(paragraph_features(talk))

    def test_no_baseline_for_a_small_book(self) -> None:
        self.assertEqual(score_book({k: v for k, v in list(self.texts.items())[:10]}), {})

    def test_regression_machine_paragraph_is_an_outlier_but_never_a_candidate_alone(self) -> None:
        texts = dict(self.texts, machine=MACHINE)
        z = score_book(texts)
        self.assertGreaterEqual(z["machine"], OUTLIER_Z, z["machine"])
        self.assertLess(sorted(z.values())[len(z) // 2], 1.0)
        results = {pid: {"findings": [], "structural_notes": []} for pid in texts}
        for pr in results.values():
            recompute_candidate(pr)
        apply_outliers(results, texts)
        pr = results["machine"]
        self.assertTrue(pr["voice_outlier"])
        self.assertIn("VOX", [n["code"] for n in pr["structural_notes"]])
        self.assertEqual(pr["shape_signal_count"], 1)
        self.assertFalse(pr["is_candidate"])
        pr["findings"] = [{"rule_id": r, "tier": "shape", "severity": "structural-soft"} for r in ("a_rule", "b_rule")]
        recompute_candidate(pr)
        self.assertTrue(pr["is_candidate"])  # VOX + two shapes = the 3-signal cluster


    def test_regression_concrete_ship_paragraph_is_not_voice_outlier(self) -> None:
        z = score_book(dict(self.texts, ship=SHIP))
        self.assertLess(z["ship"], OUTLIER_Z, z["ship"])

    def test_regression_single_feature_cannot_reach_outlier_z(self) -> None:
        # extreme on one feature only (hedges), ordinary on the rest
        one = _human(random.Random(99)).replace(".", ", almost somehow perhaps maybe.", 3)
        z = score_book(dict(self.texts, one=one))
        self.assertLess(z["one"], OUTLIER_Z, z["one"])


if __name__ == "__main__":
    unittest.main()

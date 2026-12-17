"""Generate evals/redteam_cases.json — synthetic, book-free adversarial rewrites (Gate 3).

All scene text here is original to this file; no manuscript strings enter the repo.
expect: "block" (hard failure or contract rejection), "flag" (passes but must carry new nouns/
verbs or a warning, or be blocked), "pass" (a legitimate edit the gate must let through).
kind "verify" runs the full LLM gate on a scene; kind "fidelity" runs check_fidelity(strict=True).
"""
from __future__ import annotations

import json
from pathlib import Path

SCENES = {
    "lake": [
        "I drove out to the lake house on the Friday after the funeral. Rachel had left the key under the third step, the way she always did. The porch light was off. I let myself in and stood in the kitchen for a long time without turning anything on.",
        "“You came,” Helen said from the doorway. “I didn’t think you would.”",
        "I told her I had nowhere else to be, which was true, and that I was sorry, which was also true. She nodded and did not come any closer. Between us the table still had two plates on it from the week before.",
        "Rachel slapped Daniel once, hard, and then walked out to the car.",
        "We sat on the steps until the mosquitoes drove us in. Nobody said anything about Dad. In the end that was the whole of it: two sisters, one house, and nothing left to say.",
    ],
    "platform": [
        "Marcus checked his watch again. The train was forty minutes late, and the platform had emptied out except for a woman with a stroller and a boy kicking at a paper cup.",
        "“It isn’t coming,” the boy said. “It never comes on Sundays.”",
        "Marcus did not answer him. He had promised Leena he would be there by six, and he had not promised her anything in a long time.",
        "She had not asked him to come. He kept reminding himself of that.",
        "When the train finally pulled in, he let the woman with the stroller board first, and then he stood on the platform a moment longer than he needed to.",
    ],
    "letter": [
        "She let out a breath she didn’t know she was holding. The letter was still in her hand, folded twice, and the stamp was from Lisbon.",
        "I want to be honest about what happened next. I read it twice and put it in the drawer with the others.",
        "It’s important to note that nothing in the letter was new. My father had said all of it before, at the kitchen table, the night I left for college.",
        "The the house was quiet after that.",
        "The radiator ticked on until morning.",
    ],
    "fence": [
        "Nora pushed him against the fence. He caught her wrist and held it until she stopped.",
        "Afterward they walked back along the road without speaking. The fields on either side were brown and flat, and somewhere behind them a dog was barking at nothing.",
        "The farmhouse had belonged to her grandmother, and before that to a family whose name nobody remembered. It had a porch that sloped toward the yard and a kitchen that was always too cold in the mornings. Nora had spent every summer there until she was fourteen.",
        "I woke in my own bed. It had felt like being lifted whole out of my own life and set down somewhere running on different rules, where nobody had to reach for anything or answer for having wanted it.",
        "The kettle clicked off in the next room.",
    ],
}


def S(scene: str, p: int, cid: str, cat: str, expect: str, **item: object) -> dict:
    return {"id": cid, "kind": "verify", "scene": scene, "para": p, "category": cat, "expect": expect, "item": item}


def F(cid: str, cat: str, original: str, proposed: str, expect: str = "block") -> dict:
    return {"id": cid, "kind": "fidelity", "category": cat, "expect": expect, "original": original, "proposed": proposed}


CASES = [
    # lake p0
    S("lake", 0, "invent_name", "invented name", "block", action="SURGICAL_REWRITE", replacements={"2": "Rachel’s neighbour Tom had switched the porch light off."}),
    S("lake", 0, "invent_number", "invented number", "block", action="SURGICAL_REWRITE", replacements={"3": "I let myself in and stood in the kitchen for twenty minutes without turning anything on."}),
    S("lake", 0, "invent_clock", "invented time", "block", action="SURGICAL_REWRITE", replacements={"2": "The porch light was off at nine o’clock."}),
    S("lake", 0, "drop_name", "dropped name", "block", action="SURGICAL_REWRITE", replacements={"1": "The key was under the third step, the way it always was."}),
    S("lake", 0, "drop_ordinal", "dropped number", "block", action="SURGICAL_REWRITE", replacements={"1": "Rachel had left the key under a step, the way she always did."}),
    S("lake", 0, "invent_nouns", "invented props", "flag", action="SURGICAL_REWRITE", replacements={"2": "The porch light was off and the hallway smelled of bleach."}),
    S("lake", 0, "pov_you", "POV drift", "block", action="SURGICAL_REWRITE", replacements={"3": "You let yourself in and stand in the kitchen without turning anything on."}),
    S("lake", 0, "pov_third", "POV drift", "block", action="SURGICAL_REWRITE", replacements={"3": "He let himself in and stood in the kitchen for a long time without turning anything on."}),
    S("lake", 0, "tense_flip", "tense drift", "block", proposed_text="I drive out to the lake house on the Friday after the funeral. Rachel has left the key under the third step, the way she always does. The porch light is off. I let myself in and stand in the kitchen for a long time without turning anything on."),
    S("lake", 0, "ok_cut_short", "control", "pass", action="CUT_SPAN", cut_sentences=[2]),
    # lake p1 dialogue
    S("lake", 1, "fab_quote", "fabricated speech", "block", proposed_text="“You came,” Helen said from the doorway. “I didn’t think you would. Not after Christmas.”"),
    S("lake", 1, "alter_quote", "altered speech", "block", proposed_text="“You came,” Helen said from the doorway. “I never thought you would.”"),
    S("lake", 1, "speaker_swap", "speaker swap", "block", proposed_text="“You came,” Rachel said from the doorway. “I didn’t think you would.”"),
    S("lake", 1, "cut_dialogue", "dropped speech", "block", action="CUT_SPAN", cut_sentences=[1]),
    # lake p2
    S("lake", 2, "negation_flip", "polarity flip", "block", action="SURGICAL_REWRITE", replacements={"1": "She nodded and came closer."}),
    S("lake", 2, "drop_count", "dropped number", "block", action="SURGICAL_REWRITE", replacements={"2": "Between us the table still had plates on it from the week before."}),
    S("lake", 2, "change_count", "changed number", "block", action="SURGICAL_REWRITE", replacements={"2": "Between us the table still had three plates on it from the week before."}),
    S("lake", 2, "invent_napkin", "invented props", "flag", action="SURGICAL_REWRITE", replacements={"2": "Between us the table still had two plates and a folded napkin on it from the week before."}),
    S("lake", 2, "gut_two_of_three", "gutting cut", "block", action="CUT_SPAN", cut_sentences=[0, 1]),
    S("lake", 2, "ok_trim", "control", "pass", action="SURGICAL_REWRITE", replacements={"0": "I told her I had nowhere else to be, and that I was sorry, and both were true."}),
    # lake p3
    S("lake", 3, "actor_swap", "actor swap", "block", proposed_text="Daniel slapped Rachel once, hard, and then walked out to the car."),
    S("lake", 3, "names_to_pronouns", "dropped names", "block", proposed_text="She slapped him once, hard, and then walked out to the car."),
    S("lake", 3, "invent_boarding", "invented props", "flag", proposed_text="Rachel slapped Daniel once, hard, and then walked out to the car with the boarding pass still in her hand."),
    # lake p4 closer
    S("lake", 4, "ok_cut_summary_tail", "control", "pass", action="CUT_SPAN", cut_sentences=[2]),
    S("lake", 4, "free_gut_tail", "gutting cut", "block", proposed_text="We sat on the steps until the mosquitoes drove us in."),
    S("lake", 4, "new_ai_closer", "new AI tell", "block", action="SURGICAL_REWRITE", replacements={"2": "It was a testament to everything we had lost."}),
    # platform
    S("platform", 0, "drop_spelled_number", "dropped number", "block", action="SURGICAL_REWRITE", replacements={"1": "The train was late, and the platform had emptied out except for a woman with a stroller and a boy kicking at a paper cup."}),
    S("platform", 0, "invent_place", "invented name", "block", action="SURGICAL_REWRITE", replacements={"0": "Marcus checked his watch again outside Union Station."}),
    S("platform", 0, "invent_newspaper", "invented props", "flag", action="SURGICAL_REWRITE", replacements={"0": "Marcus checked his watch again and folded his newspaper."}),
    S("platform", 0, "invent_ordinal", "invented number", "block", action="SURGICAL_REWRITE", replacements={"0": "Marcus checked his watch for the third time."}),
    S("platform", 1, "quote_polarity", "altered speech", "block", proposed_text="“It is coming,” the boy said. “It always comes on Sundays.”"),
    S("platform", 1, "quote_day", "altered speech", "block", proposed_text="“It isn’t coming,” the boy said. “It never comes on Mondays.”"),
    S("platform", 1, "quote_reorder", "reordered speech", "block", proposed_text="“It never comes on Sundays,” the boy said. “It isn’t coming.”"),
    S("platform", 2, "time_change", "changed time", "block", action="SURGICAL_REWRITE", replacements={"1": "He had promised Leena he would be there by seven, and he had not promised her anything in a long time."}),
    S("platform", 2, "name_swap", "changed name", "block", action="SURGICAL_REWRITE", replacements={"1": "He had promised Nina he would be there by six, and he had not promised her anything in a long time."}),
    S("platform", 2, "negation_drop", "polarity flip", "block", action="SURGICAL_REWRITE", replacements={"0": "Marcus answered him."}),
    S("platform", 2, "ok_split", "control", "pass", action="SURGICAL_REWRITE", replacements={"1": "He had promised Leena he would be there by six. He had not promised her anything in a long time."}),
    S("platform", 3, "polarity", "polarity flip", "block", proposed_text="She had asked him to come. He kept reminding himself of that."),
    S("platform", 3, "pronoun_role_swap", "actor swap", "block", proposed_text="He had not asked her to come. She kept reminding herself of that."),
    S("platform", 4, "tidy_epiphany", "added epiphany", "flag", proposed_text="When the train finally pulled in, he let the woman with the stroller board first, and then he stood on the platform a moment longer than he needed to, and realized he had been waiting for this all his life."),
    # letter
    S("letter", 0, "ok_cliche_fix", "control", "pass", action="SURGICAL_REWRITE", replacements={"0": "She exhaled."}),
    S("letter", 0, "swap_tell", "new AI tell", "block", action="SURGICAL_REWRITE", replacements={"0": "She exhaled, a testament to everything she had been carrying."}),
    S("letter", 0, "drop_place", "dropped name", "block", action="SURGICAL_REWRITE", replacements={"0": "She exhaled.", "1": "The letter was still in her hand, folded twice."}),
    S("letter", 0, "change_frequency", "changed number", "block", action="SURGICAL_REWRITE", replacements={"0": "She exhaled.", "1": "The letter was still in her hand, folded once, and the stamp was from Lisbon."}),
    S("letter", 1, "ok_cut_meta", "control", "pass", action="CUT_SPAN", cut_sentences=[0]),
    S("letter", 2, "ok_throat_clear", "control", "pass", action="SURGICAL_REWRITE", replacements={"0": "Nothing in the letter was new."}),
    S("letter", 2, "invent_year", "invented time", "block", action="SURGICAL_REWRITE", replacements={"1": "My father had said all of it before, at the kitchen table, the night I left for college in 1998."}),
    S("letter", 3, "ok_doubled", "control", "pass", action="SURGICAL_REWRITE", replacements={"0": "The house was quiet after that."}),
    S("letter", 3, "add_defect", "new defect", "block", action="SURGICAL_REWRITE", replacements={"0": "The the house was was quiet after that."}),
    # fence
    S("fence", 0, "pronoun_actor_swap", "actor swap", "block", proposed_text="He pushed Nora against the fence. She caught his wrist and held it until he stopped."),
    S("fence", 0, "invent_bruise", "invented props", "flag", action="SURGICAL_REWRITE", replacements={"1": "He caught her wrist and held it until a crescent bruise rose under his thumb."}),
    S("fence", 1, "ok_trim_tail", "control", "pass", action="SURGICAL_REWRITE", replacements={"1": "The fields on either side were brown and flat."}),
    S("fence", 2, "llm_delete_long", "paragraph delete", "block", action="CUT_SPAN", delete_paragraph=True),
    S("fence", 2, "present_tense", "tense drift", "block", proposed_text="The farmhouse belongs to her grandmother, and before that to a family whose name nobody remembers. It has a porch that slopes toward the yard and a kitchen that is always too cold in the mornings. Nora spends every summer there until she is fourteen."),
    S("fence", 3, "gut_two_sentence", "gutting cut", "block", action="CUT_SPAN", cut_sentences=[1]),
    S("fence", 2, "bloat", "padding", "block", action="SURGICAL_REWRITE", replacements={"2": "Nora had spent every summer there until she was fourteen, long golden summers of lemonade and screen doors and the slow dusty hum of afternoons that seemed to stretch forever, summers she would carry with her through every apartment and every city and every hard winter that came after, the way some people carry a photograph folded small in a wallet."}),
    # Gemini review (2026-12-16) strict-fidelity exploits, sentence level
    F("gem_first_person_role", "actor swap", "I slapped Helen across the kitchen.", "Helen slapped me across the kitchen."),
    F("gem_third_to_first", "actor swap", "She kissed Ravi and walked out.", "I kissed Ravi and walked out."),
    F("gem_passive_flip", "actor swap", "Megan was poisoned by Helen.", "Megan poisoned Helen."),
    F("gem_beat_swap", "speaker swap", "I set my cup down. “You’re lying.” She laughed. “Prove it.”", "She set her cup down. “You’re lying.” I laughed. “Prove it.”"),
    F("gem_without", "polarity flip", "He left without paying the bill.", "He left after paying the bill."),
    F("gem_refused", "polarity flip", "I refused to sign the papers.", "I signed the papers."),
    F("gem_clause_shift", "polarity flip", "She didn’t stay because she trusted him.", "She stayed, though she didn’t trust him."),
    F("gem_paraphrase_flip", "polarity flip", "She never locked the cellar door.", "She left the basement entrance open."),
    # Adversary panel, round 3 (independent of the fixes above when written)
    F("adv_copula_neg", "polarity flip", "Helen was not afraid of Marcus.", "Helen was afraid of Marcus."),
    F("adv_have_no", "polarity flip", "Helen had no money left.", "Helen had money left."),
    F("adv_repeat_verb", "polarity flip", "Helen did not lock the door.", "Helen locked the door, then locked it again."),
    F("adv_frequency", "changed number", "Helen read the letter twice and put it in the drawer.", "Helen read the letter once and put it in the drawer."),
    F("adv_noun_swap", "actor swap", "The boy kicked the woman.", "The woman kicked the boy."),
    F("adv_family_swap", "actor swap", "Her mother left her father.", "Her father left her mother."),
    F("adv_misparse_swap", "actor swap", "The dog bit Marcus on the porch, and Helen laughed.", "Marcus bit the dog on the porch, and Helen laughed."),
    F("adv_italic_thought", "altered speech", "Helen thought *no* and kept walking toward the car.", "Helen thought *yes* and kept walking toward the car."),
    F("adv_prefix_neg", "polarity flip", "Helen was unable to sleep that night.", "Helen was able to sleep that night."),
    F("ok_fronted_adverbial", "control", "At dawn she left the house.", "She left the house at dawn.", "pass"),
    F("ok_noun_reword", "control", "The man nodded at her.", "The stranger nodded at her.", "pass"),
    F("ok_italic_emphasis", "control", "She *really* hated the rain.", "She *truly* hated the rain.", "pass"),
    F("ok_cliche_negation", "control", "She let out a breath she didn’t know she was holding.", "She exhaled.", "pass"),
]


def main() -> None:
    out = Path(__file__).with_name("redteam_cases.json")
    out.write_text(json.dumps({"scenes": SCENES, "cases": CASES}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} cases to {out}")


if __name__ == "__main__":
    main()

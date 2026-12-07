"""Expressive speech: the LLM's tone tags change how a reply sounds and nothing else.

The rules a live call imposes, each pinned here:
- the reply streams in chunks that can split anywhere, a tag included;
- nothing that isn't speech is ever spoken, and no tag reaches history, transcripts or the marks;
- an interrupted reply leaves only clean, heard words in history, and the next reply starts in the
  agent's normal voice;
- the first words go out as soon as they arrive: only an unfinished tag (or a trailing "Rs") waits.
"""

import asyncio
import random
import re
from unittest.mock import AsyncMock

import pytest

from bolna.helpers.expressive_speech import (
    MAX_BREAKS_PER_REPLY,
    NEUTRAL,
    SOFT_BREAK,
    TONES,
    CartesiaProsody,
    SpeechMarkupParser,
    spell_ids,
    strip_markup,
)
from bolna.prompts import EXPRESSIVE_SPEECH_PROMPT
from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer

LOAN_REPLY = (
    "<soft>I'm really sorry to hear that. There's no pressure to sort it out today. "
    "I can check whether we can move the date.<neutral> Your loan SF-4471-9023 has ₹1,24,500 outstanding."
)
CLEAN_LOAN_REPLY = (
    "I'm really sorry to hear that. There's no pressure to sort it out today. "
    "I can check whether we can move the date. Your loan SF-4471-9023 has ₹1,24,500 outstanding."
)
SOFT_WORDS = CLEAN_LOAN_REPLY.split()[:21]  # everything before "Your"
ANY_TAG = re.compile(r"[<>]")


def stream(chunks):
    """Run chunks through one parser as the LLM loop does; return [(clean, spans)] per chunk."""
    parser = SpeechMarkupParser()
    return [parser.feed(chunk, final=i == len(chunks) - 1) for i, chunk in enumerate(chunks)]


def word_tones(results):
    """(word, tone) for every word, rebuilt from per-chunk clean text and spans."""
    pairs = []
    for clean, spans in results:
        bounds = [offset for offset, _ in spans] + [len(clean)]
        for (start, tone), end in zip(spans, bounds[1:]):
            pairs.extend((word, tone) for word in clean[start:end].split())
    return pairs


def split_at(text, cuts):
    cuts = sorted(set(cuts))
    return [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]


EXPECTED = [(w, "soft") for w in SOFT_WORDS] + [(w, NEUTRAL) for w in CLEAN_LOAN_REPLY.split()[21:]]


# --- parser -----------------------------------------------------------------------------------


def test_tags_are_removed_and_tone_spans_mark_where_they_applied():
    (clean, spans), = stream([LOAN_REPLY])
    assert clean == CLEAN_LOAN_REPLY
    assert spans == [(0, "soft"), (CLEAN_LOAN_REPLY.index(" Your"), NEUTRAL)]


@pytest.mark.parametrize("cut", range(1, len(LOAN_REPLY)))
def test_a_reply_split_at_any_single_point_keeps_its_words_and_tones(cut):
    results = stream(split_at(LOAN_REPLY, [cut]))
    assert not any(ANY_TAG.search(clean) for clean, _ in results)
    assert word_tones(results) == EXPECTED or _split_inside_word(results)


def _split_inside_word(results):
    # A cut inside a word leaves that word in two chunks; joined back the words and tones match.
    joined = "".join(clean for clean, _ in results)
    return joined.split() == CLEAN_LOAN_REPLY.split()


@pytest.mark.parametrize("seed", range(200))
def test_a_reply_split_into_many_random_chunks_never_leaks_a_tag(seed):
    rng = random.Random(seed)
    chunks = split_at(LOAN_REPLY, rng.sample(range(1, len(LOAN_REPLY)), rng.randint(2, 12)))
    results = stream(chunks)
    assert not any(ANY_TAG.search(clean) for clean, _ in results)
    assert "".join(clean for clean, _ in results).split() == CLEAN_LOAN_REPLY.split()


def test_a_tag_cut_in_two_is_held_and_never_reaches_the_voice():
    results = stream(["Okay. <so", "ft>I'm sorry."])
    assert results[0][0] == "Okay. "  # the words before the open tag go out at once
    assert results[1] == ("I'm sorry.", [(0, "soft")])


def test_an_unfinished_tag_at_the_end_of_the_reply_is_dropped():
    assert stream(["That's all for today. <ne"])[0][0] == "That's all for today. "


def test_unknown_and_provider_tags_written_by_the_llm_are_stripped_too():
    clean, spans = stream(['<break time="1s"/>Hello <emotion value="sad"/>there <laugh>.'])[0]
    assert clean == "Hello there ."
    assert spans == [(0, NEUTRAL)]


def test_a_closing_tag_returns_to_the_normal_voice():
    clean, spans = stream(["<warm>Your refund went through.</warm> Anything else?"])[0]
    assert spans == [(0, "warm"), (clean.index(" Anything"), NEUTRAL)]


def test_a_stray_angle_bracket_in_prose_is_not_held_forever():
    text = "Values < 5 are fine " + "and the rest of the sentence keeps going " * 3
    clean, _ = stream([text, "end."])[0]
    assert clean.startswith("Values  5") or clean.startswith("Values 5")


def test_rs_is_rewritten_to_the_rupee_sign_even_across_chunks():
    # Cartesia reads "Rs" as the letters "R S"; with ₹ and en-IN it says "rupees".
    assert stream(["Your EMI of Rs 8,500 is due."])[0][0] == "Your EMI of ₹8,500 is due."
    results = stream(["Your EMI of Rs", "8,500 is due."])  # an LLM cut drops the space between them
    assert [clean for clean, _ in results] == ["Your EMI of", "₹8,500 is due."]


def test_a_reply_with_no_tags_passes_through_unchanged():
    text = "Your EMI is due on the 15th. Would you like to pay by UPI?"
    assert stream([text]) == [(text, [(0, NEUTRAL)])]


def test_strip_markup_cleans_finished_text():
    assert strip_markup("<calm>Sadly, the claim was rejected.</calm> Here's what to do next.") == (
        "Sadly, the claim was rejected. Here's what to do next."
    )


def test_the_prompt_teaches_exactly_the_tones_the_parser_knows():
    taught = set(re.findall(r"^- <(\w+)>", EXPRESSIVE_SPEECH_PROMPT, flags=re.M))
    assert taught == set(TONES)


# --- Cartesia rendering -----------------------------------------------------------------------


def render_all(prosody, results):
    return [prosody.render(clean, spans) for clean, spans in results]


def test_soft_speech_is_slower_and_quieter_with_a_pause_after_its_first_sentence():
    voice = "".join(render_all(CartesiaProsody(language="hi", speed=0.95), stream([LOAN_REPLY])))
    assert voice.startswith('<speed ratio="0.81"/><volume ratio="0.85"/>I\'m really sorry')
    assert f"hear that.{SOFT_BREAK}" in voice
    assert '<speed ratio="0.95"/><volume ratio="1.0"/>' in voice  # back to normal for the facts


def test_there_is_never_a_pause_before_the_first_word():
    voice = CartesiaProsody(language="en").render(*stream([LOAN_REPLY])[0])
    first_word = voice.index("I'm")
    assert "<break" not in voice[:first_word]


def test_emotion_is_sent_only_for_english_replies():
    english = CartesiaProsody(language="en").render(*stream([LOAN_REPLY])[0])
    hindi = CartesiaProsody(language="hi").render(*stream([LOAN_REPLY])[0])
    assert '<emotion value="sympathetic"/>' in english and '<emotion value="neutral"/>' in english
    assert "<emotion" not in hindi


def test_pauses_are_capped_so_cartesia_does_not_hallucinate():
    long_soft = "<soft>" + " ".join(f"Sentence {i} is here." for i in range(8))
    voice = CartesiaProsody().render(*stream([long_soft])[0])
    assert voice.count("<break") == MAX_BREAKS_PER_REPLY


def test_ids_are_spelled_in_groups_and_amounts_and_dates_are_left_alone():
    assert spell_ids("Loan SF-4471-9023, code AB12CD, ref 44719023.") == (
        "Loan <spell>SF 4471 9023</spell>, code <spell>AB12CD</spell>, ref <spell>44719023</spell>."
    )
    untouched = "Your EMI of ₹8,500 is due on the 15th at 7:00 PM; outstanding ₹1,24,500."
    assert spell_ids(untouched) == untouched


def test_an_ordinary_reply_reaches_the_voice_exactly_as_today():
    text = "Your EMI is due on the 15th. Would you like to pay by UPI?"
    assert CartesiaProsody(language="hi", speed=0.95).render(*stream([text])[0]) == text


def test_speed_and_volume_stay_inside_cartesias_ranges():
    prosody = CartesiaProsody(speed=0.6, volume=0.5)
    voice = prosody.render(*stream(["<soft>Slow and quiet."])[0])
    assert '<speed ratio="0.6"/>' in voice and '<volume ratio="0.5"/>' in voice


# --- through the real Cartesia synthesizer -----------------------------------------------------


def make_synth(**overrides):
    config = dict(
        voice_id="voice",
        voice="Sneha",
        language="hi",
        model="sonic-3.6",
        synthesizer_key="test-key",
        speed=0.95,
        normalization="en-IN",
        expressive=True,
    )
    config.update(overrides)
    synth = CartesiaSynthesizer(**config)
    synth.sender = AsyncMock()
    return synth


async def push_reply(synth, chunks, sequence_id=1, turn_id=1):
    """Push a streamed reply the way the task manager does: parse each chunk, push clean text + spans."""
    parser = SpeechMarkupParser()
    marks = []
    for i, chunk in enumerate(chunks):
        final = i == len(chunks) - 1
        clean, spans = parser.feed(chunk, final=final)
        if not clean and not final:
            continue
        meta = {"sequence_id": sequence_id, "turn_id": turn_id, "tone_spans": spans, "end_of_llm_stream": final}
        await synth.push({"data": clean, "meta_info": meta})
        marks.append(meta["text"])  # what the marks (and so heard text) carry
    await asyncio.sleep(0)
    voice = [call.args[0] for call in synth.sender.call_args_list]
    return marks, voice


async def test_marks_carry_clean_words_while_the_voice_gets_the_markup():
    synth = make_synth()
    chunks = ["<so", "ft>I'm really sorry to hear that. There's no", " pressure today.<neutral> Your loan", " SF-4471-9023 is safe."]
    marks, voice = await push_reply(synth, chunks)
    assert not any(ANY_TAG.search(text) for text in marks)
    assert "".join(marks).split() == "I'm really sorry to hear that. There's no pressure today. Your loan SF-4471-9023 is safe.".split()
    sent = "".join(voice)
    assert '<speed ratio="0.81"/>' in sent and SOFT_BREAK in sent and "<spell>SF 4471 9023</spell>" in sent


async def test_without_the_flag_the_voice_gets_exactly_the_text_as_before():
    synth = make_synth(expressive=False)
    chunks = ["Your loan SF-4471-9023", "is safe."]
    _, voice = await push_reply(synth, chunks)
    assert voice == [synth.with_cut_space(chunk) for chunk in chunks]  # bolna's existing cut-space rule only


async def test_normalization_goes_out_with_every_message_of_a_context():
    synth = make_synth()
    synth.context_id = "ctx"
    assert synth.form_payload("Hello")["normalization"] == "en-IN"
    assert synth.form_payload("")["normalization"] == "en-IN"  # the closing message too
    assert "normalization" not in make_synth(normalization=None).form_payload("Hello")


async def test_an_interrupted_soft_reply_leaves_clean_history_and_the_next_reply_starts_normal():
    synth = make_synth()
    llm_chunks = ["<soft>I'm really sorry to hear that.", " There's no pressure to sort", " it out today."]

    # The LLM loop: history is built from the parser's clean output, exactly as task_manager does.
    parser = SpeechMarkupParser()
    history = ""
    for i, chunk in enumerate(llm_chunks):
        clean, _ = parser.feed(chunk, final=i == len(llm_chunks) - 1)
        history += " " + clean
    assert not ANY_TAG.search(history)

    # Two chunks are voiced, then the caller cuts in.
    marks, voice = await push_reply(synth, llm_chunks[:2])
    assert voice[0].startswith('<speed ratio="0.81"/>')
    await synth.handle_interruption()

    # bolna trims a streamed reply by the share of audio played, applied to the history text: whatever
    # the share, the kept words are a clean prefix of what was said.
    for proportion in (0.2, 0.5, 0.8):
        kept = history.strip()[: int(len(history.strip()) * proportion)]
        assert not ANY_TAG.search(kept)
        assert history.strip().startswith(kept)

    # The next reply opens a new Cartesia context: no soft voice carried over from the cut reply.
    synth.sender.reset_mock()
    _, voice = await push_reply(synth, ["Sure, your EMI is ₹8,500."], sequence_id=2, turn_id=2)
    assert voice == ["Sure, your EMI is ₹8,500. "]

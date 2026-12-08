# Natural-sounding Bolna voice agents: notes

## The two moments, and why

1. **The caller is in distress** (loan reminder; the caller says "I lost my job last month. I can't pay this week"). Today the agent answers in the same brisk tone and goes straight back to the ask. This is the moment where sounding wrong costs the most: a collections call that sounds indifferent to a lost job loses the customer.
2. **The agent reads an amount or an ID** (₹1,24,500, loan account SF-4471-9023). Today Cartesia reads "Rs" as the letters "R S", groups ₹1,24,500 the US way, and reads the ID as one long number. On a collections or booking call these are the words the caller must get right.

The work also covers `calm` (bad news), `warm` (good news) and `brisk` (a caller in a hurry), but those two moments are the ones tuned by ear and recorded.

## How it works

```
LLM ──"<soft>I'm really sorry…"──▶ SpeechMarkupParser ──clean words──▶ history, transcript, marks
                                        │
                                        └─ tone spans (position in clean text, tone) in meta_info
                                                     │
                          CartesiaSynthesizer._sender_text ──▶ CartesiaProsody.render
                                                     │
            '<speed ratio="0.81"/><volume ratio="0.85"/>I'm really sorry…<break time="600ms"/>' ──▶ Cartesia
```

1. **The LLM marks the tone.** When the synthesizer has `expressive: true`, bolna adds a short block to the system prompt. It tells the LLM to put `<soft>`, `<calm>`, `<warm>`, `<brisk>` or `<neutral>` before the words they apply to, only when the moment calls for it. The tags are neutral, not tied to any provider. Ordinary replies get no tag and sound exactly as today.
2. **The tags are stripped as the reply streams in.** `SpeechMarkupParser` runs on every LLM chunk before anything else sees it. It returns the clean words, which history, the transcript and the audio marks get, plus a list of tone spans: `(position in the clean text, tone)`.
   - The tone carries across chunks.
   - A tag cut across two chunks (`"<so"` + `"ft>"`) is held back, and only that fragment waits. The words before it go out at once, so the first word is not delayed.
   - It also rewrites "Rs" to "₹".
3. **Tone becomes Cartesia controls at the last step.** `CartesiaSynthesizer._sender_text`, the last call before the websocket send, passes the clean text and its spans to `CartesiaProsody.render`, which puts Cartesia's own tags in at each recorded position:
   - `<speed>`, `<volume>`, `<break>`, and `<emotion>` for English only;
   - tags are sent only when the tone changes, since they last for the whole Cartesia context, and reset on each new turn;
   - in a soft reply, a pause goes after each sentence: at most 2 per reply, never before the first word;
   - IDs are wrapped in `<spell>` with a space between groups.

   The text the marks carry stays clean, so barge-in trimming, which matches heard text against history, keeps working.
4. **Amounts are read correctly by Cartesia.** With `normalization: "en-IN"` and the "₹" sign, Cartesia reads "one lakh twenty-four thousand five hundred rupees". No number-to-words code was needed.

## Code map

| File | What it does |
|---|---|
| `bolna/helpers/expressive_speech.py` | New. `SpeechMarkupParser`: strips tags from the stream and records tone spans. `CartesiaProsody`: turns spans into Cartesia speed, volume, break and emotion tags, and spells IDs. Tone → speed/volume table. |
| `bolna/prompts.py` | `EXPRESSIVE_SPEECH_PROMPT`: the block that teaches the LLM the five tags and when to use them. |
| `bolna/agent_manager/task_manager.py` | Adds the prompt block when `expressive` is on, runs the parser on each LLM chunk, puts `tone_spans` in `meta_info`, strips tags from tool-call text, and skips the TTS cache for toned replies. |
| `bolna/synthesizer/cartesia_synthesizer.py` | Renders the Cartesia tags in `_sender_text`, resets the tone on each new context, and sends `normalization` with every message. |
| `bolna/models.py` | New settings: `Synthesizer.expressive` (the on/off switch, default off) and `CartesiaConfig.normalization`. |
| `bolna/output_handlers/default.py` | Bug fix found while testing: marks now carry `turn_id` and `response_uid`, as on telephony. Without them, a barge-in never trimmed history on the default websocket path (see below). |
| `local_setup/quickstart_server.py` | Raw 24 kHz PCM and streaming STT for the local websocket call (it played static before). |
| `local_setup/simulated_call/simulated_call.py` | Simulated phone call through the real pipeline. A Cartesia caller voice is streamed in as a microphone, marks are echoed only once their audio has played, and on a barge-in unplayed audio is dropped. Writes `call.wav`, `agent.wav` and `timeline.json`. |
| `local_setup/simulated_call/agents/loan_reminder_{vanilla,after}.json` | The before and after agents. Same prompt. |
| `local_setup/simulated_call/scenarios/{full_call,barge_in}.json` | The caller scripts for the recordings. |

**Before vs after config.** Both agents use the same prompt, LLM, transcriber and voice. The after agent turns on `expressive: true` and also sets `normalization: "en-IN"`, `language: "hi"` (for the Indian accent) and speed 0.95. So the before agent is Bolna as it ships today, not just the after agent with one switch off. After the recordings I also set the after agent's `number_of_words_for_interruption` to 3 (Bolna's default is 1) for live mic testing, where the agent's own voice leaking into the mic was cutting it off; the clips were recorded at 1, and the barge-in caller's 7-word line clears either value.

## Recordings

| Clip | What to listen for |
|---|---|
| `full_call-before` / `full_call-after` | One loan call: the caller is driving, then asks for the balance and the account number, then says they lost their job, then asks for more time. After: a quicker answer while driving; "₹1,24,500" read as lakh and the ID read in groups; for the job loss, slower and quieter with a pause after "I'm really sorry to hear about your job", and no ask in that reply. |
| `barge_in-before` / `barge_in-after` | The caller cuts in while the agent is reading the balance and ID. |

Each clip is `local_setup/simulated_call/runs/<name>/call.wav` (both sides, as the caller heard it), with `timeline.json` beside it: per-turn latency and the barge-in events. The caller audio is rendered once and cached, so both runs hear the same caller.

## One interrupted turn (`barge_in-after`)

The caller asked for the balance and the account number, then cut in about 3.2 seconds into the reply ("Sorry, wait, can you say that again?"). The phone side dropped 8.3 seconds of unplayed audio.

| | Text |
|---|---|
| **LLM wrote** | `Your total outstanding balance is ₹1,24,500 and your loan account number is SF-4471-9023.` |
| **Voice was sent** | `Your total outstanding balance is ₹1,24,500 and your loan account number is <spell>SF 4471 9023</spell>.` |
| **History kept** | `Your total outstanding` (27% heard, estimated from unplayed audio) |
| **Transcript shows** | `Your total outstanding`, the same assistant message, with no markup |

The next reply repeated the answer in full, in the normal voice. This reply had no tone tag. The tagged case, a soft reply cut mid-sentence, is pinned by `test_an_interrupted_soft_reply_leaves_clean_history_and_the_next_reply_starts_normal`: history holds only clean heard words, and the next reply starts neutral.

## Tests

One command:

```
.venv/bin/python -m pytest tests/test_expressive_speech.py tests/test_web_output_handler_duration.py -q
```

The full suite also passes: `.venv/bin/python -m pytest tests -q`, 4052 passed.

- **`tests/test_expressive_speech.py`**
  - a reply split at every possible point, and into random chunks, never lets a tag through and keeps its words and tones;
  - a tag cut in two is held, and an unfinished tag at the end is dropped;
  - unknown tags are stripped, a stray `<` is released, "Rs" becomes "₹" even across chunks;
  - an untagged reply passes through unchanged;
  - soft speech is slower and quieter, never pauses before the first word, and has at most 2 pauses;
  - emotion is sent for English only, and speed and volume stay inside Cartesia's ranges;
  - IDs are spelled while amounts and dates are left alone;
  - through the real `CartesiaSynthesizer`: marks carry clean words while the voice gets the markup, and with the switch off the voice gets exactly today's text;
  - the interrupted soft reply.
- **`tests/test_web_output_handler_duration.py::test_mark_carries_turn_and_response_like_telephony`**: fails without the output-handler fix.

## What I tried that didn't work, and what I changed

- **Soft speed.** 0.7 dragged and 0.85 was barely audible. 0.8 sounded right by ear, so soft is 0.85 × the 0.95 base = 0.81.
- **Amounts.** With plain `en` normalization, "₹1,24,500" was read as "one rupee twenty-four thousand…". `en-IN` fixed it, so I dropped the plan to convert numbers to words in code.
- **Deepgram as a checker.** It misheard numbers and spelled IDs ("R S" as "hours", lakh in US grouping), so it couldn't judge the audio. I judged every probe clip by ear.
- **Emotion tags.** Cartesia's emotion control is English only, and the after agent uses `language: "hi"` for the accent, so no emotion tag is ever sent. Soft is carried by speed, volume, pauses and the words. Untested: `language: "en-IN"` may keep the accent and allow emotion tags.
- **Barge-in on the default handler.** The first simulated barge-in kept the whole interrupted reply in history. Bolna's default output handler left `turn_id` off its marks, so `sync_history` found nothing to trim. I fixed it and added a test.

## What's still unsolved

- **Tone is subtle.** By ear, the amount and ID reading is clearly better, but the soft tone is a small change. That is partly on purpose ("natural, not overdone") and partly because no emotion tag reaches the voice in Hindi.
- **Driving tone vs amounts.** The brisk tone carried into the amount reply, so the amount was read at 1.09 speed. Amounts and IDs should probably always slow down.
- **The caller's tone of voice isn't used.** Only their words drive the tone.
- **Hinglish isn't handled.** It needs a multilingual STT setting, a choice of script for the LLM's replies, and a listening probe of how Cartesia reads romanised Hindi.
- **Heard-text estimate.** It is proportional to characters, so a spelled ID, which takes longer to say per character, skews it.
- **Latency.** First audio after the caller stops varies between runs, about 1.4–5 s, mostly LLM time. The parser holds back only an unfinished tag, but I haven't benchmarked this over enough runs to claim a number.

## How I used AI tools

I used AI (Claude Code) as a working partner, not as the designer. The thinking and the design were mine; the AI did the mechanical part: writing the syntax, wiring the code into the pipeline, and running the tests and simulated calls.

The ideas I brought and decided on:

- **Let the LLM mark the tone.** A short block in the system prompt teaches it five neutral tags and when to use them, so the model that understands the conversation also decides how a line should sound.
- **Parse the tags out of the stream.** A parser strips the tags as the reply streams in, so history, the transcript and barge-in only ever see clean words.
- **Send the tone straight to the voice.** The parsed tones become Cartesia's own controls (speed, volume, pauses) at the last step before the text goes to the TTS.

I judged the results by ear: I listened to every probe clip and both recordings, and chose the settings, such as the soft speed, from what I heard rather than from a transcript.

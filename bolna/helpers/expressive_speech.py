"""Expressive speech: the LLM marks how a stretch of its reply should sound, the voice hears it.

The LLM writes a small, provider-neutral tone tag before the words it applies to, e.g.
``<soft>I'm really sorry to hear that.`` (the tags are listed in EXPRESSIVE_SPEECH_PROMPT). Two
pieces turn that into speech:

* ``SpeechMarkupParser`` runs on the LLM stream, chunk by chunk, before anything else sees the text.
  It removes every tag, so history, transcripts and the text attached to each audio mark only ever
  hold the words. It returns, with each clean chunk, where the tone changes inside it. A tag cut
  across two chunks is held back until it completes; nothing else is held, so the first words of a
  reply go out exactly as fast as before.
* ``CartesiaProsody`` runs at the last step before text is sent to Cartesia. It turns the tone
  spans into Cartesia's inline speed, volume, break and (English only) emotion tags, and wraps IDs in
  ``<spell>``. Only the text sent to the voice changes; the text the marks carry stays clean, which
  keeps barge-in trimming (it searches history for the heard text) working.
"""

import re

NEUTRAL = "neutral"

# tone -> (speed multiplier, volume multiplier, Cartesia emotion for English replies)
# Multipliers apply to the agent's configured speed/volume. Soft at 0.85 of a 0.95 base lands on the
# ~0.8 that sounded gently slower by ear; 0.7 dragged, 0.85 of 1.0 was barely audible.
TONES = {
    NEUTRAL: (1.0, 1.0, None),
    "soft": (0.85, 0.85, "sympathetic"),  # the caller shares hardship: slower, quieter, pauses
    "calm": (0.92, 1.0, "calm"),  # the agent delivers bad news: steady, a little slower
    "warm": (1.05, 1.05, "happy"),  # the agent delivers good news: a little brighter
    "brisk": (1.15, 1.0, None),  # the caller is in a hurry: quicker
}

# Cartesia's documented ranges.
SPEED_RANGE = (0.6, 1.5)
VOLUME_RANGE = (0.5, 2.0)

SOFT_BREAK = '<break time="600ms"/>'
# Cartesia warns that several breaks close together can make the model hallucinate.
MAX_BREAKS_PER_REPLY = 2

# A complete tag: <soft>, </soft>, <break time="1s"/>, <emotion value="sad"/> ... Every one is
# removed; only the tone names carry meaning. Bounded so a stray "<" in prose can't swallow a reply.
_TAG = re.compile(r"<\s*(/?)\s*([A-Za-z][A-Za-z_:-]{0,30})\b[^<>]{0,60}>")
# The longest open "<..." worth waiting for before treating the "<" as stray text.
_MAX_PENDING_TAG = 80
# "Rs 8,500", "Rs. 8,500", "INR 8,500": Cartesia reads "Rs" as the letters "R S". With the rupee
# sign and en-IN normalization it reads "eight thousand five hundred rupees" and Indian lakh grouping.
_RUPEES = re.compile(r"\b(?:Rs\.?|INR)\s?(?=\d)")
# A chunk that ends on "Rs" may have its amount in the next chunk; that one word waits for it.
_TRAILING_RUPEES = re.compile(r"(?:^|(?<=\s))(?:Rs\.?|INR)$")
# Loan, booking and order IDs: a run of letters/digits with at least one digit and either a letter
# or a hyphen, e.g. SF-4471-9023, AB12CD, 4471-9023. Plain amounts (8,500), dates (15th) and times
# don't match: they need a digit run of 6+ to count as an ID on their own.
_ID = re.compile(
    r"(?<![\w₹,.])("
    r"(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]{2,}(?:-[A-Z0-9]+)+"  # SF-4471-9023
    r"|(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,}"  # AB12CD
    r"|\d{2,}(?:-\d{2,})+"  # 4471-9023
    r"|\d{6,}"  # 44719023
    r")(?![\w-]|[.,]\d)"  # end of the ID: not inside a longer token or a number like 1,24,500
)
_SENTENCE_END = re.compile(r"([.!?])(\s+)(?=\S)")


class SpeechMarkupParser:
    """Strips tone tags from one streamed reply; one instance per LLM generation."""

    def __init__(self):
        self.tone = NEUTRAL
        self._held = ""  # an open tag cut at a chunk boundary
        self._held_word = ""  # a trailing "Rs" whose amount may start the next chunk

    def feed(self, chunk, final=False):
        """Return (clean_text, tone_spans) for one LLM chunk.

        tone_spans is a list of (offset in clean_text, tone): the tone the chunk starts in, then
        each change. On the final chunk anything still held is released (an unfinished tag is
        dropped, never spoken).
        """
        chunk = chunk or ""
        text = self._held + chunk
        if self._held_word:
            # LLM wrappers drop the space at a cut, so a held word is a whole word: re-add the space
            # unless the next chunk brings its own or starts the amount ("Rs" + "8,500" -> "₹8,500").
            joiner = "" if not text or text[0].isspace() or text[0].isdigit() else " "
            text = self._held_word + joiner + text
        self._held = self._held_word = ""

        # Hold back an open "<" that could still become a tag.
        cut = text.rfind("<")
        if cut != -1 and ">" not in text[cut:]:
            tail = text[cut:]
            if final:
                text = text[:cut]  # an unfinished tag at the very end is markup, never speech
            elif len(tail) <= _MAX_PENDING_TAG:
                text, self._held = text[:cut], tail
            else:
                text = text[:cut] + tail[1:]  # too long to be a tag: a stray "<"

        if not final and not self._held:
            trailing = _TRAILING_RUPEES.search(text)
            if trailing:
                text, self._held_word = text[: trailing.start()].rstrip(), trailing.group(0)

        spans = [(0, self.tone)]
        out = []
        length = 0
        position = 0
        for match in _TAG.finditer(text):
            piece = text[position : match.start()]
            out.append(piece)
            length += len(piece)
            position = match.end()
            closing, name = match.group(1), match.group(2).lower()
            if name in TONES:
                tone = NEUTRAL if closing else name
                if tone != self.tone:
                    self.tone = tone
                    if spans[-1][0] == length:
                        spans[-1] = (length, tone)
                    else:
                        spans.append((length, tone))
        out.append(text[position:])
        clean = "".join(out)

        # Removing a tag between two spaces leaves a double space; removing one at the start of a
        # sentence can leave a leading space. Collapse both without moving the span offsets far:
        # recompute offsets against the collapsed text.
        clean, spans = _collapse_spaces(clean, spans)
        clean, spans = _normalize_rupees(clean, spans)
        return clean, spans


def strip_markup(text):
    """Remove every tag from a finished piece of LLM text (history, logs, tool-call preambles)."""
    if not text:
        return text
    parser = SpeechMarkupParser()
    clean, _ = parser.feed(text, final=True)
    return clean


def _remap(spans, mapping):
    return [(mapping(offset), tone) for offset, tone in spans]


def _collapse_spaces(text, spans):
    if "  " not in text:
        return text, spans
    kept = []
    index_map = []
    for i, ch in enumerate(text):
        index_map.append(len(kept))
        if ch == " " and kept and kept[-1] == " ":
            continue
        kept.append(ch)
    index_map.append(len(kept))
    return "".join(kept), _remap(spans, lambda o: index_map[o])


def _normalize_rupees(text, spans):
    if not _RUPEES.search(text):
        return text, spans
    pieces = []
    index_map = [0] * (len(text) + 1)
    position = 0
    produced = 0
    for match in _RUPEES.finditer(text):
        for i in range(position, match.start()):
            index_map[i] = produced + (i - position)
        produced += match.start() - position
        pieces.append(text[position : match.start()])
        for i in range(match.start(), match.end()):
            index_map[i] = produced
        pieces.append("₹")
        produced += 1
        position = match.end()
    for i in range(position, len(text) + 1):
        index_map[i] = produced + (i - position)
    pieces.append(text[position:])
    return "".join(pieces), _remap(spans, lambda o: index_map[o])


def _clamp(value, bounds):
    low, high = bounds
    return round(min(high, max(low, value)), 2)


def spell_ids(text):
    """Wrap IDs in Cartesia <spell> tags, with a space between groups so each group gets a pause."""
    return _ID.sub(lambda m: "<spell>" + m.group(1).replace("-", " ") + "</spell>", text)


class CartesiaProsody:
    """Turns clean text plus tone spans into the text Cartesia is sent, for one generation context.

    Inline tags persist through a Cartesia context, so a tone is announced once when it starts and
    undone when it ends; ``reset()`` on every new context.
    """

    def __init__(self, language="en", speed=1.0, volume=1.0):
        self.language = language or "en"
        self.base_speed = speed or 1.0
        self.base_volume = volume or 1.0
        self.reset()

    def reset(self):
        self.tone = NEUTRAL
        self.emotion_set = False
        self.breaks = 0
        self.pending_break = False

    @property
    def emotions_supported(self):
        # Cartesia's emotion control is English only.
        return self.language.lower().startswith("en")

    def _switch_to(self, tone):
        speed_mult, volume_mult, emotion = TONES[tone]
        tags = [
            f'<speed ratio="{_clamp(self.base_speed * speed_mult, SPEED_RANGE)}"/>',
            f'<volume ratio="{_clamp(self.base_volume * volume_mult, VOLUME_RANGE)}"/>',
        ]
        if self.emotions_supported:
            if emotion:
                tags.append(f'<emotion value="{emotion}"/>')
                self.emotion_set = True
            elif self.emotion_set:
                tags.append('<emotion value="neutral"/>')
                self.emotion_set = False
        self.tone = tone
        return "".join(tags)

    def _break(self):
        if self.breaks >= MAX_BREAKS_PER_REPLY:
            return ""
        self.breaks += 1
        return SOFT_BREAK

    def _soft_pauses(self, segment):
        """A pause after each finished sentence in soft speech, but never before its first word."""

        def pause(match):
            gap = self._break()
            return f"{match.group(1)}{gap}{match.group(2)}" if gap else match.group(0)

        segment = _SENTENCE_END.sub(pause, segment)
        self.pending_break = segment.rstrip().endswith((".", "!", "?"))
        return segment

    def render(self, text, spans=None):
        if not text:
            return text
        spans = spans or [(0, self.tone)]
        bounds = [offset for offset, _ in spans] + [len(text)]
        parts = []
        for (start, tone), end in zip(spans, bounds[1:]):
            segment = text[start:end]
            if not segment:
                if tone != self.tone:
                    parts.append(self._switch_to(tone))
                continue
            if self.pending_break and segment.strip():
                if tone == "soft" and self.tone == "soft":
                    parts.append(self._break())
                self.pending_break = False
            if tone != self.tone:
                parts.append(self._switch_to(tone))
            segment = spell_ids(segment)
            if tone == "soft":
                segment = self._soft_pauses(segment)
            parts.append(segment)
        return "".join(parts)

"""Simulated phone call against a running quickstart server, through the real pipeline.

The caller's lines are rendered once to speech (Cartesia, a different voice from the agent's) and
streamed into the call in real time as if from a microphone, so every turn goes through the
transcriber, the interruption manager, the LLM and the synthesizer exactly as a live call does.
On the agent side the script behaves like a phone: it plays the agent's audio on a real-time
clock, echoes each mark back only once the audio before it has played, and on a barge-in drops
the audio that was never heard.

Outputs, in --out:
    call.wav      both voices mixed, as the caller would have heard the call
    agent.wav     the agent's audio alone
    timeline.json per-turn timings (caller line end -> agent's first audio) and events

Usage (server running on :5001, agent created from agents/loan_reminder_vanilla.json or _after.json):
    .venv/bin/python local_setup/simulated_call/simulated_call.py \
        --agent-id <id> --scenario local_setup/simulated_call/scenarios/full_call.json \
        --out local_setup/simulated_call/runs/full_call-before
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import websockets
from dotenv import load_dotenv

MIC_RATE = 16000  # what the transcriber is configured for
AGENT_RATE = 24000  # what the default output handler streams
FRAME_SECONDS = 0.1  # mic frame size
AGENT_IDLE_SECONDS = 1.5  # no agent audio for this long, and playback finished => agent is done
GAP_BEFORE_REPLY_SECONDS = 0.6  # caller's natural pause before answering
CARTESIA_TTS_URL = "https://api.cartesia.ai/tts/bytes"


def render_caller_line(text, voice_id, cache_dir):
    """Caller line as 16 kHz mono PCM, cached on disk so before/after runs get identical audio."""
    key = hashlib.sha256(f"{voice_id}|{text}".encode()).hexdigest()[:16]
    path = cache_dir / f"{key}.pcm"
    if path.exists():
        return path.read_bytes()
    body = json.dumps(
        {
            "model_id": "sonic-3.6",
            "transcript": text,
            "voice": {"mode": "id", "id": voice_id},
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": MIC_RATE},
            "language": "en",
        }
    ).encode()
    request = urllib.request.Request(
        CARTESIA_TTS_URL,
        data=body,
        headers={
            "X-API-Key": os.environ["CARTESIA_API_KEY"],
            "Cartesia-Version": "2025-04-16",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        pcm = response.read()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    return pcm


class Call:
    def __init__(self, ws):
        self.ws = ws
        self.loop = asyncio.get_running_loop()
        self.t0 = self.loop.time()
        # Agent playback, modelled as a phone speaker on a real-time clock.
        self.play_end = self.t0
        self.pending_marks = []  # (time the audio before it finishes playing, mark name)
        self.agent_segments = []  # [start, samples]: audio as it will be heard
        self.last_agent_audio_rx = self.t0
        self.agent_audio_since = None  # first agent audio received after the caller's last line
        # Caller "microphone".
        self.caller_queue = bytearray()
        self.caller_segments = []  # [start, samples at 16 kHz]
        self.caller_speaking = asyncio.Event()
        self.events = []

    def now(self):
        return self.loop.time()

    def log(self, kind, **data):
        self.events.append({"t": round(self.now() - self.t0, 3), "event": kind, **data})

    # --- agent side -------------------------------------------------------------------------
    def on_agent_audio(self, pcm):
        now = self.now()
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
        start = max(now, self.play_end)
        self.play_end = start + len(samples) / AGENT_RATE
        self.agent_segments.append([start, samples])
        self.last_agent_audio_rx = now
        if self.agent_audio_since is None:
            self.agent_audio_since = now
            self.log("agent_first_audio")

    def on_mark(self, name):
        self.pending_marks.append((self.play_end, name))

    def on_clear(self):
        """Barge-in: whatever has not played yet is never heard, and its marks are never echoed."""
        now = self.now()
        dropped = 0.0
        kept = []
        for start, samples in self.agent_segments:
            end = start + len(samples) / AGENT_RATE
            if start >= now:
                dropped += end - start
                continue
            if end > now:
                cut = int((now - start) * AGENT_RATE)
                dropped += end - now
                samples = samples[:cut]
            kept.append([start, samples])
        self.agent_segments = kept
        self.pending_marks.clear()
        self.play_end = now
        self.log("clear", dropped_seconds=round(dropped, 2))

    async def echo_marks(self):
        while True:
            now = self.now()
            due = [name for at, name in self.pending_marks if at <= now]
            self.pending_marks = [(at, name) for at, name in self.pending_marks if at > now]
            for name in due:
                await self.ws.send(json.dumps({"type": "mark", "name": name}))
            await asyncio.sleep(0.02)

    def agent_idle(self):
        now = self.now()
        return now - self.last_agent_audio_rx >= AGENT_IDLE_SECONDS and now >= self.play_end + 0.3

    async def receive(self):
        async for raw in self.ws:
            message = json.loads(raw)
            kind = message.get("type")
            if kind == "audio" and message.get("data"):
                self.on_agent_audio(base64.b64decode(message["data"]))
            elif kind == "mark":
                self.on_mark(message["name"])
            elif kind == "clear":
                self.on_clear()
            else:
                self.log("server_message", message=message)

    # --- caller side ------------------------------------------------------------------------
    async def microphone(self):
        """Stream 100 ms frames in real time: the caller's line when speaking, silence otherwise."""
        frame_bytes = int(MIC_RATE * FRAME_SECONDS) * 2
        next_tick = self.now()
        while True:
            if self.caller_queue:
                frame = bytes(self.caller_queue[:frame_bytes])
                del self.caller_queue[:frame_bytes]
                frame = frame.ljust(frame_bytes, b"\x00")
                if not self.caller_queue:
                    self.caller_speaking.clear()
            else:
                frame = b"\x00" * frame_bytes
            await self.ws.send(json.dumps({"type": "audio", "data": base64.b64encode(frame).decode()}))
            next_tick += FRAME_SECONDS
            await asyncio.sleep(max(0, next_tick - self.now()))

    async def say(self, pcm, text):
        self.caller_segments.append([self.now(), np.frombuffer(pcm, dtype=np.int16)])
        self.log("caller_starts", text=text, seconds=round(len(pcm) / 2 / MIC_RATE, 2))
        self.caller_queue.extend(pcm)
        self.caller_speaking.set()
        while self.caller_speaking.is_set():
            await asyncio.sleep(0.02)
        self.log("caller_ends", text=text)
        self.agent_audio_since = None

    async def wait_until(self, condition, timeout):
        deadline = self.now() + timeout
        while not condition():
            if self.now() > deadline:
                return False
            await asyncio.sleep(0.05)
        return True


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    scenario = json.loads(Path(args.scenario).read_text())
    cache_dir = Path(__file__).resolve().parent / "caller_audio_cache"
    # "speak", when given, is what the caller's voice is sent (it may carry Cartesia tone tags, so a
    # line like "I lost my job" sounds the way a real caller would say it); "say" is the line itself.
    lines = [
        render_caller_line(turn.get("speak", turn["say"]), scenario["caller_voice_id"], cache_dir)
        for turn in scenario["turns"]
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(f"{args.server}/chat/v1/{args.agent_id}", max_size=None) as ws:
        call = Call(ws)
        tasks = [asyncio.create_task(job()) for job in (call.receive, call.echo_marks, call.microphone)]
        turns = []
        try:
            # The agent speaks first.
            await call.wait_until(lambda: call.agent_audio_since is not None, timeout=20)
            await call.wait_until(call.agent_idle, timeout=60)
            for turn, pcm in zip(scenario["turns"], lines):
                barge_in_ms = turn.get("barge_in_after_ms")
                if barge_in_ms is not None:
                    await call.wait_until(lambda: call.agent_audio_since is not None, timeout=20)
                    await asyncio.sleep(barge_in_ms / 1000)
                else:
                    await call.wait_until(call.agent_idle, timeout=60)
                    await asyncio.sleep(GAP_BEFORE_REPLY_SECONDS)
                await call.say(pcm, turn["say"])
                line_end = call.now()
                await call.wait_until(lambda: call.agent_audio_since is not None, timeout=20)
                first_audio = call.agent_audio_since
                turns.append(
                    {
                        "caller": turn["say"],
                        "barge_in_after_ms": barge_in_ms,
                        "caller_end_to_agent_first_audio_ms": round((first_audio - line_end) * 1000)
                        if first_audio
                        else None,
                    }
                )
            await call.wait_until(call.agent_idle, timeout=60)
            await asyncio.sleep(0.5)
        finally:
            for task in tasks:
                task.cancel()
            call.log("call_ends")

    write_outputs(call, turns, scenario, out)


def write_outputs(call, turns, scenario, out):
    def place(segments, rate):
        placed = []
        for start, samples in segments:
            if rate != AGENT_RATE and len(samples):
                positions = np.linspace(0, len(samples) - 1, int(len(samples) * AGENT_RATE / rate))
                samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.int16)
            placed.append((int((start - call.t0) * AGENT_RATE), samples))
        return placed

    agent = place(call.agent_segments, AGENT_RATE)
    caller = place(call.caller_segments, MIC_RATE)
    length = max([offset + len(s) for offset, s in agent + caller] or [0])

    def mix(parts):
        track = np.zeros(length, dtype=np.int32)
        for offset, samples in parts:
            track[offset : offset + len(samples)] += samples
        return np.clip(track, -32768, 32767).astype(np.int16)

    for name, parts in (("call.wav", agent + caller), ("agent.wav", agent)):
        with wave.open(str(out / name), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(AGENT_RATE)
            wav.writeframes(mix(parts).tobytes())

    (out / "timeline.json").write_text(
        json.dumps({"scenario": scenario["name"], "turns": turns, "events": call.events}, indent=2, ensure_ascii=False)
    )
    print(json.dumps({"out": str(out), "seconds": round(length / AGENT_RATE, 1), "turns": turns}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--server", default="ws://127.0.0.1:5001")
    asyncio.run(run(parser.parse_args()))

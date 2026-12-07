import asyncio
import pyaudio
import websockets
import logging
import base64
import json
import wave
import time
import argparse
import sounddevice as sd
import numpy as np
from dotenv import load_dotenv
import os
import queue
import threading

load_dotenv()
# Argument parsing
parser = argparse.ArgumentParser(description="Client for WebSocket communication")

audio_queue = queue.Queue()

# Set up logging
logging.basicConfig(level=logging.INFO)

play_audio_task = None

# Audio settings
format = pyaudio.paInt16
channels = 1
rate = 16000
chunk = 8000
audio = pyaudio.PyAudio()
start_time = time.time()
chunks = []
interruption_message = 0

# WebSocket server address based on connection type
server_url = "ws://localhost:5001"  # os.getenv("BOLNA_WS_SERVER_URL")
assistant_id = os.getenv("ASSISTANT_ID")
logging.info(f"Assistant ID {os.getenv('ASSISTANT_ID')}")
uri = f"{server_url}/chat/v1/{assistant_id}"

# Audio queue to store audio frames
input_queue = asyncio.Queue()


# Callback function to add audio frames to the queue
def _callback(input_data, frame_count, time_info, status_flags):
    input_queue.put_nowait(input_data)
    logging.debug(f"Audio frame added to the queue")
    return (input_data, pyaudio.paContinue)


# Coroutine to open microphone stream and start sending audio
async def microphone():
    print("Starting microphone")
    stream = audio.open(
        format=format, channels=channels, rate=rate, input=True, frames_per_buffer=chunk, stream_callback=_callback
    )

    stream.start_stream()
    print("Listening")
    while stream.is_active():
        await asyncio.sleep(0.1)

    stream.stop_stream()
    stream.close()


async def emitter(ws):
    while True:
        audio_frame = await input_queue.get()
        base64_audio_frame = base64.b64encode(audio_frame).decode("utf-8")
        data = json.dumps({"type": "audio", "data": base64_audio_frame})

        global start_time
        start_time = time.time()
        await ws.send(data)
        logging.debug("Audio frame sent to WebSocket server")


# Playback state, shared with the sounddevice callback thread. The server follows every audio chunk
# with a mark and treats a mark echoed back as "the caller heard everything before it", so a mark is
# echoed only once the playhead passes the audio queued ahead of it.
playback_lock = threading.Lock()
pending_audio = []  # int16 arrays not yet handed to the sound card
queued_samples = 0  # samples ever queued
played_samples = 0  # samples ever played
pending_marks = []  # (sample position the mark follows, mark name)
ws_conn = None


def audio_callback(outdata, frames, time, status):
    global played_samples
    out = outdata[:, 0]
    filled = 0
    with playback_lock:
        while filled < frames and pending_audio:
            head = pending_audio[0]
            take = min(len(head), frames - filled)
            out[filled : filled + take] = head[:take]
            filled += take
            if take == len(head):
                pending_audio.pop(0)
            else:
                pending_audio[0] = head[take:]
        played_samples += filled
    out[filled:] = 0


def start_audio_stream():
    stream = sd.OutputStream(samplerate=24000, channels=1, dtype=np.int16, callback=audio_callback, blocksize=2048)
    stream.start()
    return stream


async def play_audio():
    """Echo each mark back to the server once the audio queued before it has played."""
    while True:
        try:
            with playback_lock:
                due = [name for position, name in pending_marks if position <= played_samples]
                pending_marks[:] = [(position, name) for position, name in pending_marks if position > played_samples]
            for name in due:
                await ws_conn.send(json.dumps({"type": "mark", "name": name}))
            await asyncio.sleep(0.02)
        except Exception as e:
            print(f"Error in playing audio: {e}")


async def receiver(ws):
    global queued_samples, played_samples
    while True:
        try:
            response = json.loads(await ws.recv())

            if response["type"] == "clear":
                # Barge-in: drop audio not yet played. Its marks are never echoed, so the server
                # keeps only what the caller actually heard.
                logging.info("Got interrupt message, dropping unplayed audio")
                with playback_lock:
                    pending_audio.clear()
                    pending_marks.clear()
                    queued_samples = played_samples
                continue

            if response["type"] == "mark":
                with playback_lock:
                    pending_marks.append((queued_samples, response["name"]))
                continue

            if response["type"] != "audio":
                print(response)
                continue

            if response.get("data") is None:
                continue
            audio = base64.b64decode(response["data"])
            if len(audio) % 2 != 0:
                audio = audio[:-1]
            samples = np.frombuffer(audio, dtype=np.int16)
            with playback_lock:
                pending_audio.append(samples)
                queued_samples += len(samples)

        except websockets.exceptions.ConnectionClosed as e:
            # The server ended the call; retrying recv() on a closed socket loops forever.
            logging.info(f"Server closed the connection: {e}")
            os._exit(0)
        except Exception as e:
            logging.error(e)


stream = start_audio_stream()


async def main():
    api_key = os.getenv("BOLNA_API_KEY", None)
    if api_key is not None:
        headers = {
            "Authorization": f"Bearer {api_key}",
        }
    else:
        headers = None
    # websockets 14+ renamed extra_headers to additional_headers.
    async with websockets.connect(uri, open_timeout=None, additional_headers=headers) as ws:
        global play_audio_task, ws_conn
        ws_conn = ws
        tasks = [microphone(), emitter(ws), receiver(ws)]
        play_audio_task = asyncio.create_task(play_audio())
        await asyncio.gather(*tasks)


print("Starting with the loop")
# Run the asyncio event loop
asyncio.run(main())

#!/usr/bin/env python3
"""
HW2 - Exercise 5: voice-controlled temperature/humidity monitor (Raspberry Pi 4).

The main loop reads the DHT-11 and uploads the samples to Redis Cloud, while
Moonshine transcribes the microphone in the background. Each completed line goes
through the staged classifier (gatekeeper, then TinyBERT only if needed) and the
predicted intent updates the global state shared with the main loop.

The script is self-contained: besides the packages in requirements.txt it only
needs the model folder (gatekeeper_opt.onnx, intent_classifier_opt.onnx,
tokenizer.json, labels.json) and the Redis credentials, read from the environment
or from a .env file next to this script:

    REDIS_HOST=...
    REDIS_PORT=...
    REDIS_USERNAME=...
    REDIS_PASSWORD=...

Usage:
    python voice_monitor.py --threshold 0.5 --model-dir results --interval 2.0
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import adafruit_dht
import numpy as np
import onnxruntime as ort
import redis
from board import D4
from dotenv import load_dotenv
from moonshine_voice import MicTranscriber, ModelArch
from tokenizers import Tokenizer

MIN_INTERVAL = 1.0  # seconds
MAX_INTERVAL = 5.0  # seconds
INTERVAL_STEP = 1.0  # seconds
MAX_LENGTH = 64  # tokens, as in training
UNKNOWN = "unknown"
INTENTS = {
    "enable_cloud",
    "disable_cloud",
    "increase_interval",
    "decrease_interval",
    UNKNOWN,
}

# Global state shared between the Moonshine callback (the only writer once the
# listener is started) and the main sensor loop (reader).
cloud_enabled = True
sampling_interval = 2.0


def clamp_interval(seconds: float) -> float:
    return max(MIN_INTERVAL, min(MAX_INTERVAL, seconds))


# ------------------------------------------------------------------------------
# Staged intent classification engine
# ------------------------------------------------------------------------------
class StagedIntentClassifier:
    """Gatekeeper followed, only when needed, by the TinyBERT intent classifier."""

    def __init__(self, model_dir: Path, threshold: float):
        self.threshold = threshold
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        if set(self.labels) != INTENTS:
            raise ValueError(
                f"{model_dir / 'labels.json'} must contain the 5 intent labels, "
                f"found {self.labels}"
            )
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.gatekeeper = ort.InferenceSession(
            str(model_dir / "gatekeeper_opt.onnx"), providers=["CPUExecutionProvider"]
        )
        self.classifier = ort.InferenceSession(
            str(model_dir / "intent_classifier_opt.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def predict(self, text: str) -> tuple[str, float, bool]:
        """Return (intent, p_supp, escalated) for a non-empty transcript."""
        encoded = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        }

        # p_supp = softmax([z_other, z_supported])[1]
        z = self.gatekeeper.run(["logits"], inputs)[0][0]
        exp = np.exp(z - np.max(z))
        p_supp = float(exp[1] / exp.sum())

        if p_supp < self.threshold:
            return UNKNOWN, p_supp, False  # early exit

        logits = self.classifier.run(["logits"], inputs)[0][0]
        return self.labels[int(np.argmax(logits))], p_supp, True


# ------------------------------------------------------------------------------
# Command execution
# ------------------------------------------------------------------------------
def execute_intent(intent: str) -> None:
    """Apply the state transition of the predicted intent."""
    global cloud_enabled, sampling_interval

    if intent == "enable_cloud":
        if cloud_enabled:
            print("[VUI] Cloud telemetry is already enabled.")
        else:
            cloud_enabled = True
            print("[VUI] Cloud telemetry enabled.")

    elif intent == "disable_cloud":
        if not cloud_enabled:
            print("[VUI] Cloud telemetry is already disabled.")
        else:
            cloud_enabled = False
            print("[VUI] Cloud telemetry disabled.")

    elif intent == "increase_interval":
        if sampling_interval >= MAX_INTERVAL:
            print(f"[VUI] Maximum sampling interval already reached ({MAX_INTERVAL:.1f} s).")
        else:
            sampling_interval = min(MAX_INTERVAL, sampling_interval + INTERVAL_STEP)
            print(f"[VUI] Sampling interval increased to {sampling_interval:.1f} s.")

    elif intent == "decrease_interval":
        if sampling_interval <= MIN_INTERVAL:
            print(f"[VUI] Minimum sampling interval already reached ({MIN_INTERVAL:.1f} s).")
        else:
            sampling_interval = max(MIN_INTERVAL, sampling_interval - INTERVAL_STEP)
            print(f"[VUI] Sampling interval decreased to {sampling_interval:.1f} s.")

    else:
        print("[VUI] Command not recognized: no device action executed.")


# ------------------------------------------------------------------------------
# Moonshine ASR listener
# ------------------------------------------------------------------------------
def create_listener(engine: StagedIntentClassifier) -> MicTranscriber:
    """Configure Moonshine and load its weights (downloaded on the first run)."""

    def on_line(line) -> None:
        # Runs on the Moonshine worker thread for every completed line.
        text = line.text.strip()
        if not text:
            return

        started = time.perf_counter()
        intent, p_supp, escalated = engine.predict(text)
        elapsed_ms = (time.perf_counter() - started) * 1000

        stage = "intent classifier" if escalated else "gatekeeper early exit"
        print(f'[VUI] "{text}" -> {intent} (p_supp = {p_supp:.3f}, {stage}, {elapsed_ms:.1f} ms)')
        execute_intent(intent)

    # Audio settings validated with our USB microphone.
    mic = (
        MicTranscriber()
        .language("en")
        .model_arch(ModelArch.TINY_STREAMING)
        .update_interval(1)
        .samplerate(44100)
        .blocksize(1048)
        .on_line(on_line)
        .on_error(lambda error: print(f"[VUI] Error: {error}"))
    )
    mic.load()
    return mic


# ------------------------------------------------------------------------------
# Sensor acquisition and cloud telemetry
# ------------------------------------------------------------------------------
def connect_redis() -> redis.Redis:
    load_dotenv()
    host = os.getenv("REDIS_HOST")
    if not host:
        raise SystemExit("ERROR: REDIS_HOST not set. Put the Redis credentials in a .env file.")

    client = redis.Redis(
        host=host,
        port=int(os.getenv("REDIS_PORT", "6379")),
        username=os.getenv("REDIS_USERNAME"),
        password=os.getenv("REDIS_PASSWORD"),
        # Do not block the sensor loop for long if the network goes down.
        socket_connect_timeout=5,
        socket_timeout=5,
    )
    try:
        print("Redis connected:", client.ping())
    except redis.RedisError as error:
        print(f"WARNING: Redis not reachable, uploads will be retried at each sample: {error}")
    return client


def get_mac_address() -> str:
    mac = uuid.getnode()
    return ":".join(f"{(mac >> shift) & 0xFF:02x}" for shift in range(40, -1, -8))


def monitor(redis_client: redis.Redis, mac_address: str) -> None:
    """Read, print and upload samples until interrupted."""
    dht_device = adafruit_dht.DHT11(D4)
    try:
        while True:
            timestamp = time.time()
            try:
                temperature = dht_device.temperature
                humidity = dht_device.humidity
            except Exception as error:
                # DHT-11 reads fail now and then: reset the device.
                print(f"Sensor read failed: {error}")
                dht_device.exit()
                dht_device = adafruit_dht.DHT11(D4)
                temperature = humidity = None

            if temperature is not None and humidity is not None:
                formatted_datetime = datetime.fromtimestamp(timestamp).strftime(
                    "%Y-%m-%d %H:%M:%S.%f"
                )
                print(
                    f"{formatted_datetime} - {mac_address}:temperature = {temperature} "
                    f"and humidity = {humidity}"
                )

                if cloud_enabled:
                    timestamp_ms = int(timestamp * 1000)
                    try:
                        redis_client.ts().add(
                            f"{mac_address}:temperature", timestamp_ms, temperature
                        )
                        redis_client.ts().add(
                            f"{mac_address}:humidity", timestamp_ms, humidity
                        )
                    except redis.RedisError as error:
                        print(f"Redis upload failed: {error}")
                else:
                    print("Cloud telemetry is off: sample not uploaded.")

            time.sleep(sampling_interval)
    finally:
        dht_device.exit()


# ------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Voice-controlled temperature/humidity monitor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="gatekeeper confidence threshold, in (0, 1)"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=Path("results"),
        help="folder with the ONNX models, tokenizer.json and labels.json",
    )
    parser.add_argument(
        "--interval", type=float, default=2.0,
        help=f"initial sampling interval in seconds, clamped to [{MIN_INTERVAL}, {MAX_INTERVAL}]",
    )
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1 (exclusive)")
    return args


def main() -> None:
    global sampling_interval

    args = parse_args()
    sampling_interval = clamp_interval(args.interval)
    if sampling_interval != args.interval:
        print(f"WARNING: --interval clamped to {sampling_interval:.1f} s")

    # Everything is loaded once, before the first command.
    engine = StagedIntentClassifier(args.model_dir, args.threshold)
    redis_client = connect_redis()
    mac_address = get_mac_address()
    mic = create_listener(engine)

    with mic:
        mic.start()
        print(
            f"Listening (threshold = {args.threshold}, interval = {sampling_interval:.1f} s). "
            "Press Ctrl+C to stop."
        )
        try:
            monitor(redis_client, mac_address)
        except KeyboardInterrupt:
            print("\nStopping...")
            mic.stop()


if __name__ == "__main__":
    main()

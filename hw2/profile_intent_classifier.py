
"""
Cella 21 – Creazione script di profiling per Raspberry Pi 4


Questo script misura:
- accuracy sul dataset E2E;
- mediana e 95° percentile della latenza del solo modello;
- dimensione del modello;
- massimo RSS del processo, come stima della RAM.
La misurazione va eseguita sul Raspberry Pi 4, non su Colab.
"""


# !writefile /content/ecai-project/hw2/profile_intent_classifier.py

import argparse
import json
import time
import resource
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("hw2/results/intent_classifier_opt.onnx")
    )

    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("hw2/results/tokenizer.json")
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("hw2/results/labels.json")
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("hw2/test_e2e.jsonl")
    )

    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=100)

    args = parser.parse_args()

    labels = json.loads(args.labels.read_text())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=64)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(args.model),
        sess_options=session_options,
        providers=["CPUExecutionProvider"]
    )

    rows = [
        json.loads(line)
        for line in args.dataset.read_text().splitlines()
        if line.strip()
    ]

    latencies = []
    correct = 0

    for i, row in enumerate(rows):
        encoded = tokenizer.encode(row["text"])

        inputs = {
            "input_ids": np.asarray(
                [encoded.ids], dtype=np.int64
            ),
            "attention_mask": np.asarray(
                [encoded.attention_mask], dtype=np.int64
            )
        }

        # Warm-up
        if i < args.warmup:
            session.run(["logits"], inputs)

        start = time.perf_counter()
        logits = session.run(["logits"], inputs)[0][0]
        elapsed = (time.perf_counter() - start) * 1000

        latencies.append(elapsed)

        predicted = labels[int(np.argmax(logits))]

        if predicted == row["fine_intent"]:
            correct += 1

    accuracy = 100.0 * correct / len(rows)

    # Linux: ru_maxrss è espresso in KiB.
    peak_ram_mb = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024

    result = {
        "model": str(args.model),
        "accuracy_percent": accuracy,
        "median_model_latency_ms": float(np.median(latencies)),
        "mean_model_latency_ms": float(np.mean(latencies)),
        "p95_model_latency_ms": float(np.percentile(latencies, 95)),
        "peak_process_ram_mb": float(peak_ram_mb),
        "model_size_mb": args.model.stat().st_size / 1e6,
        "num_samples": len(rows)
    }

    print(json.dumps(result, indent=4))

    output_path = args.model.parent / "intent_classifier_rpi4_profile.json"
    output_path.write_text(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()

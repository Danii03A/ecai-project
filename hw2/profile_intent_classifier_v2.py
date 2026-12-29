#!/usr/bin/env python3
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
    parser.add_argument("--model", type=Path, default=Path("hw2/results/intent_classifier_opt.onnx"))
    parser.add_argument("--tokenizer", type=Path, default=Path("hw2/results/tokenizer.json"))
    parser.add_argument("--labels", type=Path, default=Path("hw2/results/labels.json"))
    parser.add_argument("--dataset", type=Path, default=Path("hw2/test_e2e.jsonl"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", "--repetitions", dest="repeat", type=int, default=100)
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=64)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    rows = [
        json.loads(line) for line in args.dataset.read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError("Dataset vuoto.")

    def make_inputs(text):
        enc = tokenizer.encode(str(text))
        return {
            "input_ids": np.asarray([enc.ids], dtype=np.int64),
            "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
        }

    # Warm-up separato dalle misure
    for i in range(args.warmup):
        session.run(["logits"], make_inputs(rows[i % len(rows)]["text"]))

    latencies = []
    correct = 0
    for i in range(args.repeat):
        row = rows[i % len(rows)]
        inputs = make_inputs(row["text"])
        start = time.perf_counter()
        logits = session.run(["logits"], inputs)[0][0]
        latencies.append((time.perf_counter() - start) * 1000)
        predicted = labels[int(np.argmax(logits))]
        correct += int(predicted == row["fine_intent"])

    accuracy = 100.0 * correct / args.repeat
    # ru_maxrss è KiB su Linux (Raspberry Pi OS)
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    result = {
        "model": str(args.model),
        "accuracy_percent_on_profiled_samples": accuracy,
        "median_model_latency_ms": float(np.median(latencies)),
        "mean_model_latency_ms": float(np.mean(latencies)),
        "p95_model_latency_ms": float(np.percentile(latencies, 95)),
        "peak_process_ram_mb": float(peak_ram_mb),
        "model_size_mb": args.model.stat().st_size / 1e6,
        "num_profiled_samples": args.repeat,
        "warmup": args.warmup,
    }
    print(json.dumps(result, indent=2))
    out = args.model.parent / (args.model.stem + "_rpi4_profile.json")
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

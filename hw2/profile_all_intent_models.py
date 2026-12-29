
#!/usr/bin/env python3
"""
Run the official ECAI Lab 5 ONNX Runtime profiler on all
available intent-classifier models.

Run from the directory containing profile_onnx_runtime.py:

    python3 profile_all_intent_models.py

Expected layout:

    profile_onnx_runtime.py
    profile_all_intent_models.py
    results/
        tokenizer.json
        labels.json
        intent_classifier_fp32.onnx
        intent_classifier_opt.onnx
        intent_quantization/
            intent_classifier_int4.onnx
            intent_classifier_dynamic_int8.onnx
            intent_classifier_static_int8.onnx
"""

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_TEXT = "Start sending measurements to cloud storage."

MODEL_DIR = Path("results")

MODEL_CANDIDATES = [
    MODEL_DIR / "intent_classifier_fp32.onnx",
    MODEL_DIR / "intent_quantization" / "intent_classifier_int4.onnx",
    MODEL_DIR / "intent_quantization" / "intent_classifier_dynamic_int8.onnx",
    MODEL_DIR / "intent_quantization" / "intent_classifier_static_int8.onnx",
    MODEL_DIR / "intent_classifier_opt.onnx",
]


def main():
    parser = argparse.ArgumentParser(
        description="Run the official ECAI ONNX Runtime profiler "
                    "on all intent-classifier models."
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=100,
        help="Number of latency repetitions (HW2 requires 100).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=DEFAULT_TEXT,
        help="Text passed to the official profiling script.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="Directory containing tokenizer.json and labels.json.",
    )
    args = parser.parse_args()

    if args.repeat != 100:
        parser.error(
            "The HW2 protocol requires --repeat 100. "
            "Do not change this value for the reported measurements."
        )

    official_profiler = Path("profile_onnx_runtime.py")
    if not official_profiler.is_file():
        sys.exit(
            "ERROR: profile_onnx_runtime.py not found in the current directory."
        )

    for filename in ("tokenizer.json", "labels.json"):
        if not (args.model_dir / filename).is_file():
            sys.exit(
                f"ERROR: {filename} not found in {args.model_dir}."
            )

    models = [path for path in MODEL_CANDIDATES if path.is_file()]

    if not models:
        sys.exit("ERROR: no ONNX models found.")

    print(f"Found {len(models)} ONNX model(s).")
    print(f"Repetitions per model: {args.repeat}")
    print(f"Input text: {args.text!r}")

    for model_path in models:
        print("\n" + "=" * 72)
        print(f"PROFILING: {model_path}")
        print("=" * 72, flush=True)

        command = [
            sys.executable,
            str(official_profiler),
            args.text,
            "--model-dir",
            str(args.model_dir),
            "--onnx-path",
            str(model_path),
            "--repeat",
            str(args.repeat),
        ]

        result = subprocess.run(command, check=False)

        if result.returncode != 0:
            print(
                f"\nERROR: profiling failed for {model_path} "
                f"(exit code {result.returncode})."
            )
            sys.exit(result.returncode)

    print("\n" + "=" * 72)
    print("All model profiling runs completed.")
    print("Compare the reported metrics using the HW2 selection rule:")
    print("1. Minimum storage size.")
    print("2. Minimum median latency among models with that size.")
    print("=" * 72)


if __name__ == "__main__":
    main()

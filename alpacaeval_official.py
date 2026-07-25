#!/usr/bin/env python3
import argparse
import json
import statistics
from pathlib import Path


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--generator_name", type=str, required=True)
    parser.add_argument("--instruction_key", type=str, default="instruction")
    parser.add_argument("--output_key", type=str, default="output")
    args = parser.parse_args()

    input_path = Path(args.input_json)
    output_path = Path(args.output_json)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("input_json must be a list of examples")

    converted = []
    for i, ex in enumerate(data):
        if not isinstance(ex, dict):
            raise ValueError(f"Example {i} is not a dict")

        instruction = str(ex.get(args.instruction_key, "")).strip()
        output = str(ex.get(args.output_key, "")).strip()

        if not instruction:
            raise ValueError(f"Example {i} has empty instruction")
        if not output:
            print(f"[warning] Example {i} has empty output")

        converted.append(
            {
                "instruction": instruction,
                "output": output,
                "generator": args.generator_name,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    word_lens = [len(x["output"].split()) for x in converted]
    empty = sum(1 for x in converted if not x["output"].strip())

    print("=" * 80)
    print("Saved official AlpacaEval model outputs")
    print("input :", input_path)
    print("output:", output_path)
    print("n:", len(converted))
    print("empty outputs:", empty)
    print("mean words:", statistics.mean(word_lens))
    print("median words:", statistics.median(word_lens))
    print("min/max words:", min(word_lens), max(word_lens))
    print("generator:", args.generator_name)
    print("=" * 80)


if __name__ == "__main__":
    main()

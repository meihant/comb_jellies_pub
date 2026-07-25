#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run AlpacaEval 2.0-style evaluation robustly on a cluster.

This script does four things:
1. Converts your model output JSON to AlpacaEval official format.
2. Downloads the official GPT-4 baseline reference without using datasets.load_dataset.
3. Copies AlpacaEval evaluator configs to a writable directory.
4. Copies and patches alpaca_eval package so LC weights are written to project dir,
   not read-only site-packages.

Example:
python run_official_alpaca_eval.py \
  --input_json bench_data/alpacaeval/model_outputs_ours.json \
  --generator_name comb_jelly_qwen3_0.6b_8b
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def read_json(path: Path) -> List[Dict[str, Any]]:
    """Execute read json.
    
    Args:
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data)}")
    return data


def write_json(data: List[Dict[str, Any]], path: Path) -> None:
    """Execute write json.
    
    Args:
        data: Input value consumed by this function.
        path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def first_existing(row: Dict[str, Any], keys: List[str]) -> Optional[Any]:
    """Execute first existing.
    
    Args:
        row: Input value consumed by this function.
        keys: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def convert_to_alpacaeval_format(
    input_json: Path,
    output_json: Path,
    generator_name: str,
) -> None:
    """Execute convert to alpacaeval format.
    
    Args:
        input_json: Input value consumed by this function.
        output_json: Input value consumed by this function.
        generator_name: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    data = read_json(input_json)

    converted = []
    bad = 0

    for i, row in enumerate(data):
        instruction = first_existing(
            row,
            [
                "instruction",
                "prompt",
                "query",
                "input",
                "question",
            ],
        )
        output = first_existing(
            row,
            [
                "output",
                "response",
                "prediction",
                "completion",
                "answer",
                "text",
            ],
        )

        if instruction is None or output is None:
            bad += 1
            print("=" * 80)
            print(f"[WARN] Missing instruction/output at index {i}")
            print("keys:", list(row.keys()))
            print("row preview:", json.dumps(row, ensure_ascii=False)[:500])
            continue

        converted.append(
            {
                "instruction": str(instruction),
                "output": str(output),
                "generator": generator_name,
            }
        )

    if bad > 0:
        print(f"[WARN] Skipped {bad} malformed rows.")

    if not converted:
        raise ValueError("No valid examples after conversion.")

    write_json(converted, output_json)
    print("=" * 80)
    print("[OK] Saved AlpacaEval-format model outputs")
    print("input :", input_json)
    print("output:", output_json)
    print("n     :", len(converted))
    print("name  :", generator_name)


def inspect_outputs(path: Path, short_threshold: int = 20, max_show: int = 50) -> None:
    """Execute inspect outputs.
    
    Args:
        path: Input value consumed by this function.
        short_threshold: Input value consumed by this function.
        max_show: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    data = read_json(path)
    outputs = [str(x.get("output", "")) for x in data]
    word_lens = [len(o.split()) for o in outputs]

    if not word_lens:
        return

    empty = sum(1 for o in outputs if not o.strip())
    short = [
        (i, word_lens[i], outputs[i].replace("\n", "\\n")[:300])
        for i in range(len(outputs))
        if word_lens[i] < short_threshold
    ]

    mean_words = sum(word_lens) / len(word_lens)
    median_words = sorted(word_lens)[len(word_lens) // 2]

    print("=" * 80)
    print("[Sanity check] Candidate output length")
    print("n:", len(outputs))
    print("empty:", empty)
    print(f"mean words: {mean_words:.2f}")
    print("median words:", median_words)
    print("min/max words:", min(word_lens), max(word_lens))
    print(f"short <{short_threshold} words:", len(short), f"({len(short) / len(outputs) * 100:.2f}%)")

    if short:
        print("-" * 80)
        print(f"Showing up to {max_show} short outputs:")
        for item in short[:max_show]:
            print("=" * 80)
            print(item)


def download_official_reference(reference_json: Path) -> None:
    """Execute download official reference.
    
    Args:
        reference_json: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if reference_json.exists():
        print("=" * 80)
        print("[OK] Official reference already exists:", reference_json)
        return

    print("=" * 80)
    print("[INFO] Downloading official AlpacaEval GPT-4 baseline reference...")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required. Install with: python -m pip install huggingface_hub"
        ) from e

    reference_json.parent.mkdir(parents=True, exist_ok=True)

    src = hf_hub_download(
        repo_id="tatsu-lab/alpaca_eval",
        repo_type="dataset",
        filename="alpaca_eval_gpt4_baseline.json",
    )
    shutil.copyfile(src, reference_json)

    data = read_json(reference_json)
    print("[OK] Saved official reference")
    print("path:", reference_json)
    print("n   :", len(data))


def prepare_writable_evaluator_configs(
    project_root: Path,
    annotator_config_name: str,
    force_refresh: bool = False,
) -> Path:
    """Execute prepare writable evaluator configs.
    
    Args:
        project_root: Input value consumed by this function.
        annotator_config_name: Input value consumed by this function.
        force_refresh: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    import alpaca_eval

    alpaca_root = Path(alpaca_eval.__file__).resolve().parent
    src = alpaca_root / "evaluators_configs"
    dst = project_root / "bench_data/alpacaeval/annotators/evaluators_configs_writable"

    if not src.exists():
        raise FileNotFoundError(f"Cannot find AlpacaEval evaluators_configs: {src}")

    if force_refresh and dst.exists():
        shutil.rmtree(dst)

    if not dst.exists():
        print("=" * 80)
        print("[INFO] Copying full evaluators_configs to writable directory")
        print("src:", src)
        print("dst:", dst)
        shutil.copytree(src, dst)
    else:
        print("=" * 80)
        print("[OK] Writable evaluator configs already exist:", dst)

    config_path = dst / annotator_config_name / "configs.yaml"
    if not config_path.exists():
        print("[ERROR] Annotator config not found:", config_path)
        print("Available configs:")
        for p in sorted(dst.iterdir()):
            if p.is_dir():
                print("  ", p.name)
        raise FileNotFoundError(config_path)

    print("[OK] Using annotator config:", config_path)
    return config_path.resolve()


def prepare_patched_alpaca_eval_package(
    project_root: Path,
    force_refresh: bool = False,
) -> Path:
    """
    Copy alpaca_eval package to project_root/third_party/alpaca_eval and patch
    glm_winrate.py so length-controlled weights are saved to project directory.
    """
    import alpaca_eval

    src_pkg = Path(alpaca_eval.__file__).resolve().parent
    dst_pkg = project_root / "third_party/alpaca_eval"

    if force_refresh and dst_pkg.exists():
        shutil.rmtree(dst_pkg)

    if not dst_pkg.exists():
        print("=" * 80)
        print("[INFO] Copying alpaca_eval package to writable third_party directory")
        print("src:", src_pkg)
        print("dst:", dst_pkg)
        dst_pkg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_pkg, dst_pkg)
    else:
        print("=" * 80)
        print("[OK] Patched alpaca_eval package already exists:", dst_pkg)

    glm_file = dst_pkg / "metrics" / "glm_winrate.py"
    if not glm_file.exists():
        raise FileNotFoundError(glm_file)

    txt = glm_file.read_text(encoding="utf-8")

    old = 'save_weights_dir = Path(__file__).parent / "weights" / df["annotator"].unique()[0]'
    new = (
        f'save_weights_dir = Path("{project_root}/bench_data/alpacaeval/metrics/weights") '
        f'/ df["annotator"].unique()[0]'
    )

    if old in txt:
        txt = txt.replace(old, new)
        glm_file.write_text(txt, encoding="utf-8")
        print("[OK] Patched LC weights save path in:", glm_file)
    elif str(project_root / "bench_data/alpacaeval/metrics/weights") in txt:
        print("[OK] LC weights save path already patched in:", glm_file)
    else:
        print("[ERROR] Could not find exact line to patch in glm_winrate.py.")
        print("Candidate lines:")
        for i, line in enumerate(txt.splitlines(), start=1):
            if "save_weights_dir" in line:
                print(i, line)
        raise RuntimeError("Manual patch needed for glm_winrate.py")

    return dst_pkg.parent.resolve()


def run_alpaca_eval(
    model_outputs: Path,
    reference_outputs: Path,
    annotator_config: Path,
    generator_name: str,
    output_path: Path,
    third_party_parent: Path,
    overwrite: bool = True,
) -> None:
    """Execute run alpaca eval.
    
    Args:
        model_outputs: Input value consumed by this function.
        reference_outputs: Input value consumed by this function.
        annotator_config: Input value consumed by this function.
        generator_name: Input value consumed by this function.
        output_path: Input value consumed by this function.
        third_party_parent: Input value consumed by this function.
        overwrite: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if "OPENAI_API_KEY" not in os.environ or not os.environ["OPENAI_API_KEY"].strip():
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY='your-key'"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    old_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{third_party_parent}:{old_pythonpath}" if old_pythonpath else str(third_party_parent)

    print("=" * 80)
    print("[INFO] Verifying patched alpaca_eval import")
    check_cmd = [
        sys.executable,
        "-c",
        "import alpaca_eval; from pathlib import Path; print(Path(alpaca_eval.__file__).resolve())",
    ]
    subprocess.run(check_cmd, env=env, check=True)

    cli = shutil.which("alpaca_eval")
    if cli is None:
        raise FileNotFoundError(
            "Cannot find `alpaca_eval` CLI in PATH. Check your Python env."
        )

    cmd = [
        cli,
        "--model_outputs",
        str(model_outputs),
        "--reference_outputs",
        str(reference_outputs),
        "--annotators_config",
        str(annotator_config),
        "--name",
        generator_name,
        "--output_path",
        str(output_path),
        "--is_overwrite_leaderboard",
        "True" if overwrite else "False",
    ]

    print("=" * 80)
    print("[INFO] Running AlpacaEval")
    print(" ".join(cmd))
    print("=" * 80)

    subprocess.run(cmd, env=env, check=True)

    print("=" * 80)
    print("[OK] AlpacaEval finished.")
    print("output_path:", output_path)

    print("[INFO] Result files:")
    for p in sorted(output_path.rglob("*")):
        if p.is_file():
            print(" ", p)


def parse_args() -> argparse.Namespace:
    """Execute parse args.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project_root",
        type=str,
        default=".",
    )
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="Raw model output JSON, e.g. bench_data/alpacaeval/model_outputs_ours.json",
    )
    parser.add_argument(
        "--generator_name",
        type=str,
        required=True,
        help="Name shown in AlpacaEval result, e.g. comb_jelly_qwen3_0.6b_8b",
    )
    parser.add_argument(
        "--official_output_json",
        type=str,
        default=None,
        help="Converted AlpacaEval-format output JSON. Default: bench_data/alpacaeval/official/{generator_name}.json",
    )
    parser.add_argument(
        "--reference_json",
        type=str,
        default=None,
        help="Official GPT-4 baseline reference JSON. Default: bench_data/alpacaeval/official_reference/alpaca_eval_gpt4_baseline.json",
    )
    parser.add_argument(
        "--annotator_config_name",
        type=str,
        default="weighted_alpaca_eval_gpt4_turbo_new",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default=None,
        help="AlpacaEval output dir. Default: bench_data/alpacaeval/official_results/{generator_name}",
    )
    parser.add_argument(
        "--short_threshold",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--force_refresh_configs",
        action="store_true",
    )
    parser.add_argument(
        "--force_refresh_package",
        action="store_true",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Only convert/download/prepare, do not call alpaca_eval.",
    )

    return parser.parse_args()


def main() -> None:
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    input_json = (project_root / args.input_json).resolve() if not Path(args.input_json).is_absolute() else Path(args.input_json)

    if args.official_output_json is None:
        official_output_json = project_root / f"bench_data/alpacaeval/official/{args.generator_name}.json"
    else:
        official_output_json = Path(args.official_output_json)
        if not official_output_json.is_absolute():
            official_output_json = project_root / official_output_json

    if args.reference_json is None:
        reference_json = project_root / "bench_data/alpacaeval/official_reference/alpaca_eval_gpt4_baseline.json"
    else:
        reference_json = Path(args.reference_json)
        if not reference_json.is_absolute():
            reference_json = project_root / reference_json

    if args.result_dir is None:
        result_dir = project_root / f"bench_data/alpacaeval/official_results/{args.generator_name}"
    else:
        result_dir = Path(args.result_dir)
        if not result_dir.is_absolute():
            result_dir = project_root / result_dir

    print("=" * 80)
    print("project_root:", project_root)
    print("input_json:", input_json)
    print("official_output_json:", official_output_json)
    print("reference_json:", reference_json)
    print("generator_name:", args.generator_name)
    print("result_dir:", result_dir)
    print("=" * 80)

    if not input_json.exists():
        raise FileNotFoundError(input_json)

    convert_to_alpacaeval_format(
        input_json=input_json,
        output_json=official_output_json,
        generator_name=args.generator_name,
    )

    inspect_outputs(
        official_output_json,
        short_threshold=args.short_threshold,
        max_show=50,
    )

    download_official_reference(reference_json)

    annotator_config = prepare_writable_evaluator_configs(
        project_root=project_root,
        annotator_config_name=args.annotator_config_name,
        force_refresh=args.force_refresh_configs,
    )

    third_party_parent = prepare_patched_alpaca_eval_package(
        project_root=project_root,
        force_refresh=args.force_refresh_package,
    )

    (project_root / "bench_data/alpacaeval/metrics/weights").mkdir(parents=True, exist_ok=True)

    if args.skip_eval:
        print("[OK] skip_eval=True, stop before running alpaca_eval.")
        return

    run_alpaca_eval(
        model_outputs=official_output_json,
        reference_outputs=reference_json,
        annotator_config=annotator_config,
        generator_name=args.generator_name,
        output_path=result_dir,
        third_party_parent=third_party_parent,
        overwrite=True,
    )


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from comb_jelly import build_prompt_for_generate
import re

def get_input_device(model):
    """Execute get input device.
    
    Args:
        model: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if hasattr(model, "hf_device_map") and model.hf_device_map is not None:
        for _, dev in model.hf_device_map.items():
            if isinstance(dev, str) and dev.startswith("cuda"):
                return torch.device(dev)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_path):
    """Execute load model.
    
    Args:
        model_path: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    print(f"Loading model: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    print("CUDA:", torch.cuda.is_available(), torch.cuda.device_count())
    print("hf_device_map:", getattr(model, "hf_device_map", None))

    input_device = get_input_device(model)
    print(f"Model input device: {input_device}")

    return model, tokenizer, input_device


def load_data(input_path, is_json=False):
    """Execute load data.
    
    Args:
        input_path: Input value consumed by this function.
        is_json: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    if is_json:
        with open(input_path, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(input_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_data(output_path, data, is_json=False):
    """Execute save data.
    
    Args:
        output_path: Input value consumed by this function.
        data: Input value consumed by this function.
        is_json: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        if is_json:
            json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

def build_humaneval_instruction(query: str) -> str:
    """Execute build humaneval instruction.
    
    Args:
        query: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return f"""Complete the following Python function:
    {query}
    """
def clean_humaneval_completion(text: str) -> str:
    """
    HumanEval expects completion to be raw Python code continuation.
    Remove explanations / markdown fences / repeated imports / repeated function signature.
    """
    if not text:
        return ""

    text = text.strip()

    # If model outputs markdown code block, extract the first python code block.
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1).strip("\n")

    # Remove common leading explanation lines before code.
    lines = text.splitlines()

    # If the model repeats imports and function signature, keep only body after first def line.
    for i, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            body = lines[i + 1:]
            text = "\n".join(body)
            break

    # If the model starts with "Here is..." etc., keep from the first indented/code-looking line.
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if (
            line.startswith("    ")
            or line.startswith("\t")
            or stripped.startswith(("return ", "for ", "if ", "while ", "try:", "with ", "assert "))
        ):
            start = i
            break
    text = "\n".join(lines[start:])

    # Remove trailing markdown fence if any.
    text = text.replace("```", "").rstrip()

    # Ensure final newline.
    if text and not text.endswith("\n"):
        text += "\n"

    return text

def build_mmlu_pro_instruction(query: str) -> str:
    """Execute build mmlu pro instruction.
    
    Args:
        query: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    return f"""Answer the following multiple-choice question.
{query}
Return only the option letter, such as A, B, C, or D. Do not include explanation."""


def run_gen_batch(
    model,
    tokenizer,
    input_device,
    input_path,
    output_path,
    query_key,
    resp_key,
    is_json=False,
    batch_size=16,
    max_input_length=2048,
    max_new_tokens=512,
    enable_thinking=False,
    task_type="general",
):
    """Execute run gen batch.
    
    Args:
        model: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        input_device: Input value consumed by this function.
        input_path: Input value consumed by this function.
        output_path: Input value consumed by this function.
        query_key: Input value consumed by this function.
        resp_key: Input value consumed by this function.
        is_json: Input value consumed by this function.
        batch_size: Input value consumed by this function.
        max_input_length: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
        enable_thinking: Input value consumed by this function.
        task_type: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    print(f"Generating for {input_path} ...")

    data = load_data(input_path, is_json=is_json)

    for start in tqdm(range(0, len(data), batch_size)):
        batch_items = data[start:start + batch_size]

        prompts = []
        for item in batch_items:
            query = item[query_key]
            if task_type == "humaneval":#ensure only output code for humaneval task
                query = build_humaneval_instruction(query)
            if task_type == "mmlu_pro":#ensure only output code for mmlu_pro task
                query = build_mmlu_pro_instruction(query)
            prompt = build_prompt_for_generate(
                enable_thinking,
                tokenizer,
                query,
                "",
            )
            prompts.append(prompt)

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
        inputs = {k: v.to(input_device) for k, v in inputs.items()}

        #if task_type == "humaneval":
        #    do_sample=False
        #else:
        do_sample=True
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        prompt_len = inputs["input_ids"].shape[1]

        for i, item in enumerate(batch_items):
            response = tokenizer.decode(
                outputs[i][prompt_len:],
                skip_special_tokens=True,
            ).strip()
            if task_type == "humaneval":
                response = clean_humaneval_completion(response)
            item[resp_key] = response

    save_data(output_path, data, is_json=is_json)
    print(f"Saved to {output_path}")


def main():
    """Execute main.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        default="Qwen/Qwen3-8B",
    )
    parser.add_argument(
        "--bench_root",
        type=str,
        default="bench_data",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "humaneval", "ifeval", "alpacaeval", "mmlu_pro", "all"],
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--enable_thinking", action="store_true")

    args = parser.parse_args()

    bench_root = Path(args.bench_root)
    model, tokenizer, input_device = load_model(args.model_path)

    model_name = Path(args.model_path).name
    if args.task in ["gsm8k", "all"]:
        run_gen_batch(
            model, tokenizer, input_device,
            bench_root / "gsm8k/prompts.jsonl",
            bench_root / "gsm8k" / f"preds_{model_name}.jsonl",
            "query", "response",
            is_json=False,
            batch_size=args.batch_size,
            max_input_length=args.max_input_length,
            max_new_tokens=512,
            enable_thinking=args.enable_thinking,
        )

    if args.task in ["humaneval", "all"]:
        run_gen_batch(
            model, tokenizer, input_device,
            bench_root / "humaneval/prompts.jsonl",
            bench_root / "humaneval"/f"samples_{model_name}.jsonl",
            "query", "completion",
            is_json=False,
            batch_size=args.batch_size,
            max_input_length=args.max_input_length,
            max_new_tokens=512,
            enable_thinking=args.enable_thinking,
            task_type="humaneval",
        )

    if args.task in ["ifeval", "all"]:
        run_gen_batch(
            model, tokenizer, input_device,
            bench_root / "ifeval/prompts.jsonl",
            bench_root / "ifeval"/f"responses_{model_name}.jsonl",
            "prompt", "response",
            is_json=False,
            batch_size=args.batch_size,
            max_input_length=args.max_input_length,
            max_new_tokens=512,
            enable_thinking=args.enable_thinking,
        )

    if args.task in ["alpacaeval", "all"]:
        run_gen_batch(
            model, tokenizer, input_device,
            bench_root / "alpacaeval/model_outputs.json",
            bench_root / "alpacaeval"/f"model_outputs_{model_name}.json",
            "instruction", "output",
            is_json=True,
            batch_size=args.batch_size,
            max_input_length=args.max_input_length,
            max_new_tokens=512,
            enable_thinking=args.enable_thinking,
        )
    if args.task in ["mmlu_pro", "all"]:
        run_gen_batch(
            model, tokenizer, input_device,
            bench_root / "mmlu_pro/prompts.jsonl",
            bench_root / "mmlu_pro"/f"preds_{model_name}.jsonl",
            "query", "response",
            is_json=False,
            batch_size=args.batch_size,
            max_input_length=args.max_input_length,
            max_new_tokens=16,
            enable_thinking=args.enable_thinking,
            task_type="mmlu_pro",
        )

if __name__ == "__main__":
    main()

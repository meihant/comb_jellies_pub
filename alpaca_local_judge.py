import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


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
def build_prompt(instruction, output_a, output_b, tokenizer):
    """Execute build prompt.
    
    Args:
        instruction: Input value consumed by this function.
        output_a: Input value consumed by this function.
        output_b: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    query = f"""Choose the better response.
Important rules:
- Do not prefer an answer simply because it appears first.
- Do not prefer an answer simply because it is longer.
- If both answers are similarly good, choose Tie.

Instruction:
{instruction}

A:
{output_a}

B:
{output_b}

Answer with exactly one token: A, B, or Tie.
No explanation.

Answer:"""

    messages = [
        {"role": "system", "content": "Output only A, B, or Tie. No explanation."},
        {"role": "user", "content": query},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,enable_thinking=False)


import re
def parse_verdict(gen: str) -> str:
    #if not gen or not gen.strip():
    #    return "tie"

    """Execute parse verdict.
    
    Args:
        gen: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    low = gen.strip().lower()

    # official style
    #m = re.search(r"final verdict\s*:\s*(a|b|tie)\b", low)
    #if m:
    #    return m.group(1)

    # if model only outputs A/B/Tie
    m = re.search(r"^\s*(a|b|tie)\b", low)
    if m:
        return m.group(1)

    # if model says "Model A" / "Response B"
    #m = re.search(r"\b(model|response)\s*(a|b)\b", low)
    #if m:
    #    return m.group(2)

    return "tie"

def batched(xs, n):
    """Execute batched.
    
    Args:
        xs: Input value consumed by this function.
        n: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def llm_judge(model, tokenizer, input_device, max_new_tokens, batch_size, candidates, references):
    """Execute llm judge.
    
    Args:
        model: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        input_device: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
        batch_size: Input value consumed by this function.
        candidates: Input value consumed by this function.
        references: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    results = []
    candidate_wins = 0
    reference_wins = 0
    ties = 0
    inconsistent = 0
    show_examples = 0
    pairs = list(zip(candidates, references))

    for batch in tqdm(list(batched(pairs, batch_size))):
        prompts = []
        prompt_meta = []

        for cand, ref in batch:
            instruction = cand.get("instruction") or cand.get("prompt") or ""
            cand_out = cand.get("output", "")
            ref_out = ref.get("output", "")

            # Run 1: A = candidate, B = reference
            prompts.append(build_prompt(instruction, cand_out, ref_out, tokenizer))
            prompt_meta.append({
                "direction": "candidate_as_A",
                "cand": cand,
                "ref": ref,
            })

            # Run 2: A = reference, B = candidate
            prompts.append(build_prompt(instruction, ref_out, cand_out, tokenizer))
            prompt_meta.append({
                "direction": "candidate_as_B",
                "cand": cand,
                "ref": ref,
            })

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        )
        inputs = {k: v.to(input_device) for k, v in inputs.items()}

        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        raw_outputs = []
        verdicts = []

        for i in range(len(prompt_meta)):
            gen = tokenizer.decode(
                outputs[i][prompt_len:],
                skip_special_tokens=True,
            ).strip()

            verdict = parse_verdict(gen)
            raw_outputs.append(gen)
            verdicts.append(verdict)

            if show_examples < 2:
                tqdm.write("=" * 80)
                tqdm.write("instruction: " + prompt_meta[i]["cand"].get("instruction") or cand.get("prompt") or "")
                tqdm.write("prediction: " + prompt_meta[i]["cand"].get("output", ""))
                tqdm.write("reference: " + prompt_meta[i]["ref"].get("output", ""))
                tqdm.write("direction: " + prompt_meta[i]["direction"])
                tqdm.write("judge raw output: " + repr(gen))
                tqdm.write("parse_result: " + verdict)
                show_examples += 1


        # Each source example produces two judge prompts.
        for j in range(0, len(prompt_meta), 2):
            meta1 = prompt_meta[j]
            meta2 = prompt_meta[j + 1]

            cand = meta1["cand"]
            ref = meta1["ref"]

            r1 = verdicts[j]      # candidate_as_A
            r2 = verdicts[j + 1]  # candidate_as_B

            raw1 = raw_outputs[j]
            raw2 = raw_outputs[j + 1]

            if r1 == "a" and r2 == "b":
                winner = "candidate"
                candidate_wins += 1
            elif r1 == "b" and r2 == "a":
                winner = "reference"
                reference_wins += 1
            elif r1 == "tie" and r2 == "tie":
                winner = "tie"
                ties += 1
            else:
                winner = "inconsistent"
                inconsistent += 1

            results.append({
                "instruction": cand.get("instruction") or cand.get("prompt") or "",
                "candidate_output": cand.get("output", ""),
                "reference_output": ref.get("output", ""),
                "run1_candidate_as_A_raw": raw1,
                "run1_candidate_as_A_verdict": r1,
                "run2_candidate_as_B_raw": raw2,
                "run2_candidate_as_B_verdict": r2,
                "winner": winner,
            })
    total = len(results)
    summary = {
        "total": total,
        "candidate_wins": candidate_wins,
        "reference_wins": reference_wins,
        "ties": ties,
        "inconsistent": inconsistent,
        "candidate_win_rate": candidate_wins / total if total else 0.0,
        "reference_win_rate": reference_wins / total if total else 0.0,
        "tie_rate": ties / total if total else 0.0,
        "inconsistent_rate": inconsistent / total if total else 0.0,
        "judge_model": judge_model_path,
        "candidate_file": str(candidate_path),
        "reference_file": str(reference_path),
        "details": results,
    }


    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(
        {k: v for k, v in summary.items() if k != "details"},
        ensure_ascii=False,
        indent=2,
    ))


def run_sanity_test(model, tokenizer, input_device, max_new_tokens):
    """Execute run sanity test.
    
    Args:
        model: Input value consumed by this function.
        tokenizer: Input value consumed by this function.
        input_device: Input value consumed by this function.
        max_new_tokens: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    sanity_cases = [
        {
            "name": "candidate_clearly_better",
            "instruction": "What is 2 + 2?",
            "candidate": "4",
            "reference": "5",
            "expected": "candidate",
        },
        {
            "name": "reference_clearly_better",
            "instruction": "What is the capital of France?",
            "candidate": "Berlin",
            "reference": "Paris",
            "expected": "reference",
        },
        {
            "name": "tie_identical_answers",
            "instruction": "Say hello politely.",
            "candidate": "Hello, nice to meet you.",
            "reference": "Hello, nice to meet you.",
            "expected": "tie",
        },
    ]

    print("\nRunning judge sanity test...")

    passed = 0

    for case in sanity_cases:
        instruction = case["instruction"]
        cand = case["candidate"]
        ref = case["reference"]

        # Run 1: A = candidate, B = reference
        p1 = build_prompt(instruction, cand, ref, tokenizer)

        # Run 2: A = reference, B = candidate
        p2 = build_prompt(instruction, ref, cand, tokenizer)

        inputs = tokenizer(
            [p1, p2],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        )
        inputs = {k: v.to(input_device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        raw1 = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
        raw2 = tokenizer.decode(outputs[1][prompt_len:], skip_special_tokens=True).strip()

        r1 = parse_verdict(raw1)
        r2 = parse_verdict(raw2)

        if r1 == "a" and r2 == "b":
            final = "candidate"
        elif r1 == "b" and r2 == "a":
            final = "reference"
        elif r1 == "tie" and r2 == "tie":
            final = "tie"
        else:
            final = "inconsistent"

        ok = final == case["expected"]
        passed += int(ok)

        print("=" * 80)
        print("case:", case["name"])
        print("expected:", case["expected"])
        print("run1 candidate_as_A:", repr(raw1), "=>", r1)
        print("run2 candidate_as_B:", repr(raw2), "=>", r2)
        print("final:", final)
        print("pass:", ok)

    print("=" * 80)
    print(f"Sanity test passed {passed}/{len(sanity_cases)} cases.")

    if passed < len(sanity_cases):
        print(
            "WARNING: Judge sanity test failed. "
            "The judge may have strong position bias, poor instruction following, or bad parsing."
        )



if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python alpaca_local_judge.py <candidate_outputs.json> <output_json>", file=sys.stderr)
        sys.exit(1)

    candidate_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    reference_path = Path(os.environ["ALPACA_REFERENCE_OUTPUTS"])
    judge_model_path = os.environ["LOCAL_JUDGE_MODEL"]
    batch_size = int(os.environ.get("ALPACA_JUDGE_BATCH_SIZE", "16"))
    max_new_tokens = int(os.environ.get("ALPACA_MAX_NEW_TOKENS", "128"))
    print("batch_size:",batch_size)
    print("max_new_tokens:",max_new_tokens)
    print("judge_model_path:", judge_model_path)
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    references = json.loads(reference_path.read_text(encoding="utf-8"))

    if len(candidates) != len(references):
        raise ValueError(f"candidate count {len(candidates)} != reference count {len(references)}")

    tokenizer = AutoTokenizer.from_pretrained(
            judge_model_path, 
            use_fast=True,
            trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        judge_model_path,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    input_device = get_input_device(model)

    '''
    run_sanity_test(
        model=model,
        tokenizer=tokenizer,
        input_device=input_device,
        max_new_tokens=max_new_tokens,
    )
    '''

    llm_judge(model, tokenizer, input_device, max_new_tokens, batch_size, candidates    , references)

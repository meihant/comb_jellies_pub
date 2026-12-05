from vllm import LLM, SamplingParams
import argparse
import time

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--method_name", type=str, default="pure_LLM")
ap.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
args = ap.parse_args()

prompt = "The future of AI is"
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
prompts = [prompt] * args.batch

def get_thoughout(llm,prompts,method_name,sampling_params):
    """Execute get thoughout.
    
    Args:
        llm: Input value consumed by this function.
        prompts: Input value consumed by this function.
        method_name: Input value consumed by this function.
        sampling_params: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    t0 = time.time()    
    outputs = llm.generate(prompts, sampling_params)
    dt = time.time() - t0

    # Count generated tokens
    total_gen = sum(len(ro.outputs[0].token_ids or []) for ro in outputs)

    tps = total_gen / dt if dt > 0 else 0.0
    print(f"[DONE-{method_name}] total_gen_tokens={total_gen} time={dt:.3f}s tokens/s={tps:.1f}")

    k = min(args.batch, 4)
    for output in outputs[:k]:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

if args.method_name == "pure_LLM":
    llm = LLM(
        model=args.model,#"Qwen/Qwen3-8B",
        trust_remote_code=True,
        tensor_parallel_size=1,
    )
    get_thoughout(llm, prompts,args.method_name, sampling_params)

elif args.method_name == "pure_SLM":
    llm = LLM(
        model=args.model,#"Qwen/Qwen3-0.6B",
        trust_remote_code=True,
        tensor_parallel_size=1,
    )
    get_thoughout(llm, prompts,args.method_name, sampling_params)

elif args.method_name == "mtp":
    llm = LLM(
        model=args.model,#"XiaomiMiMo/MiMo-7B-Base",
        tensor_parallel_size=1,
        trust_remote_code=True,
        speculative_config = {
            "method": "mtp",   # Some vLLM versions use this internal method name.
            "num_speculative_tokens": 1,
        }
    )
    get_thoughout(llm, prompts,args.method_name, sampling_params)

elif args.method_name == "medusa":
    llm = LLM(
        model=args.model,#"mistralai/Mistral-7B-Instruct-v0.2",
        tensor_parallel_size=1,
        trust_remote_code=True,    
        speculative_config={
            "method": "medusa",
            "model": "FasterDecoding/medusa-vicuna-7b-v1.3",          # Path or ID of a model with Medusa heads.
            "num_speculative_tokens": 3,   # Match medusa_num_heads=3.
        }
    )
    get_thoughout(llm, prompts,args.method_name, sampling_params)

elif args.method_name == "n_gram":
    llm = LLM(
        model=args.model,#"Qwen/Qwen3-8B",
        tensor_parallel_size=1,
        speculative_config={
            "method": "ngram", # Use n-gram speculative decoding.
            "num_speculative_tokens": 3, # Propose at most three tokens per step.
            "prompt_lookup_max": 2, # Match with n-grams of length at most two.
        },
    )
    get_thoughout(llm, prompts, args.method_name, sampling_params)

elif args.method_name == "suffix_decoding":
    # ----------------------------
    # 2) Algorithmic suffix decoding (requires arctic-inference).
    # ----------------------------
    llm = LLM(
         model=args.model,#"Qwen/Qwen3-8B",
         tensor_parallel_size=1,
         speculative_config={
             "method": "suffix",
             "num_speculative_tokens": 32,  # This is the maximum proposal length.
         },
    )
    get_thoughout(llm, prompts, args.method_name, sampling_params)


elif args.method_name == "eagle3":
    llm = LLM(
        model=args.model,#"Qwen/Qwen3-8B",
        tensor_parallel_size=1,
        speculative_config={
            "method": "eagle3",
            "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
            "draft_tensor_parallel_size": 1,
            "num_speculative_tokens": 2,
         },
    )
    get_thoughout(llm, prompts, args.method_name, sampling_params)

else:
    print(f"{args.method_name} are not supportive right now!")

from typing import List
import os
import argparse
import torch
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
parser = argparse.ArgumentParser(description="Skywork Reward Model HF Server")
parser.add_argument("--model", type=str, default="../model/Skywork-Reward-V2-Qwen3-8B", help="Path to model")
parser.add_argument("--port", type=int, default=9000, help="Server port")
parser.add_argument("--device", type=str, default="cuda", help="Device to use")
parser.add_argument("--host", type=str, default="0.0.0.0")
args = parser.parse_args()

MODEL_NAME = args.model #os.getenv("model", "../model/Skywork-Reward-V2-Qwen3-8B")
DTYPE = torch.bfloat16
DEVICE = "cuda"

print(f"Loading HF reward model: {MODEL_NAME} on {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    trust_remote_code=True,
).to(DEVICE)
model.eval()

app = FastAPI()


class ScoreItem(BaseModel):
    prompt: str
    answer: str


class ScoreBatch(BaseModel):
    items: List[ScoreItem]


@torch.inference_mode()
def score_texts(texts: List[str]) -> List[float]:
    """Execute score texts.
    
    Args:
        texts: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=2048,
        return_tensors="pt",
    ).to(DEVICE)
    logits = model(**enc).logits  # [batch, num_labels]
    # Skywork reward models normally use num_labels=1; select the final dimension.
    scores = logits.squeeze(-1).float().tolist()
    if isinstance(scores, float):
        return [scores]
    return [float(s) for s in scores]


@app.post("/score")
def score_one(req: ScoreItem):
    """Execute score one.
    
    Args:
        req: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    text = f"Question:\n{req.prompt}\n\nAnswer:\n{req.answer}"
    score = score_texts([text])[0]
    return {"score": score}


@app.post("/score_batch")
def score_batch(req: ScoreBatch):
    """Execute score batch.
    
    Args:
        req: Input value consumed by this function.
    
    Returns:
        The value produced by this function, or ``None`` for side-effect-only operations.
    """
    texts = [
        f"Question:\n{item.prompt}\n\nAnswer:\n{item.answer}"
        for item in req.items
    ]
    scores = score_texts(texts)
    return {"scores": scores}


if __name__ == "__main__":
    #port = int(os.getenv("RM_PORT", "9000"))
    #uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)

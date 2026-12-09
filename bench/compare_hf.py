"""Where does a stepper's forward first diverge from transformers on a real checkpoint?

    python bench/compare_hf.py Qwen/Qwen3.5-9B --prompt "What is a page table?"

Runs the prompt through transformers (bf16, CUDA) recording the hidden state
after every layer, then through the trio stepper recording the same, and
prints the max absolute difference per layer plus the top-5 next tokens of
both.  The first layer with a large gap is where to look.
"""

from __future__ import annotations

import argparse
import gc

import torch

from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models import decoder
from trio_engine.recipe import START
from trio_engine.tokenizer import Tokenizer


def hf_trace(model_id: str, ids: list[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
    with torch.no_grad():
        out = model(torch.tensor([ids], device="cuda"), output_hidden_states=True)
    hidden = [h[0].float().cpu() for h in out.hidden_states]  # embeddings, then after each layer
    logits = out.logits[0, -1].float().cpu()
    del model, out
    gc.collect()
    torch.cuda.empty_cache()
    return hidden, logits


def trio_trace(model_id: str, ids: list[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
    lm = decoder(model_id)
    engine = Engine(START, "cuda", 0.6, chunk_for([lm]))
    engine.add(lm)
    trace: list[torch.Tensor] = []
    lm.trace = trace
    captured = {}
    original = lm.forward

    def forward(*a, **k):
        logits = original(*a, **k)
        captured["logits"] = logits[-1].float().cpu()
        return logits

    lm.forward = forward
    engine.open(pipeline.llm("lm"), {"lm": ("tokens", ids)}, {"lm": {"max_new": 1, "eos": [], "temperature": 0.0}})
    engine.step()
    return [t.float().cpu() for t in trace], captured["logits"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--prompt", default="What is a page table? Answer in two sentences.")
    a = p.parse_args()
    lm_path = decoder.__globals__["loader"].resolve(a.model)
    tok = Tokenizer(lm_path)
    ids = tok.encode(tok.chat([{"role": "user", "content": a.prompt}]))
    print(f"{len(ids)} prompt tokens")
    hf_h, hf_logits = hf_trace(a.model, ids)
    om_h, om_logits = trio_trace(a.model, ids)
    print(f"transformers: {len(hf_h)} hidden states, trio: {len(om_h)}")
    for i, (x, y) in enumerate(zip(hf_h, om_h)):
        d = (x - y).abs()
        print(f"layer {i:>3}: max {d.max():.4f} mean {d.mean():.5f} (scale {x.abs().mean():.4f})")
    for name, lg in (("transformers", hf_logits), ("trio", om_logits)):
        top = lg.topk(5)
        print(name, [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)])


if __name__ == "__main__":
    main()

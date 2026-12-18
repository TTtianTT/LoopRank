"""Model / tokenizer loading with pinned revisions, and parameter fingerprints for the frozen-backbone check."""
from __future__ import annotations

import hashlib

import torch

MODEL_REVISIONS = {
    "ByteDance/Ouro-1.4B": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "ByteDance/Ouro-2.6B": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
}


def load_tokenizer(model_id):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=MODEL_REVISIONS[model_id])


def load_model(model_id="ByteDance/Ouro-1.4B", dtype=torch.bfloat16, device="cuda", attn="sdpa"):
    from transformers import AutoModelForCausalLM

    # B300: cuDNN SDPA has no valid plan for some shapes (LoopLens lesson); keep matmuls in full fp32 / bf16.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kw = dict(revision=MODEL_REVISIONS[model_id], torch_dtype=dtype, attn_implementation=attn)
    if "Ouro" in model_id:
        kw["trust_remote_code"] = True
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def param_fingerprint(model) -> str:
    """sha256 over every parameter's bytes (in name order): detects any backbone change."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda x: x[0]):
        h.update(name.encode())
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() if p.dtype != torch.bfloat16
                 else p.detach().contiguous().view(torch.int16).cpu().numpy().tobytes())
    return h.hexdigest()

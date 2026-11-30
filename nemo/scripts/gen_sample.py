"""Generate a sample from the from-scratch nanoGPT to show it learned the box's docs."""
import glob
from transformers import AutoModelForCausalLM, GPT2TokenizerFast
ckpt = max(glob.glob("/workspace/proj/outputs/pretrain_ckpt/epoch_*_step_*/model/consolidated"), key=lambda p: int(p.split("_step_")[1].split("/")[0]))
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained(ckpt).eval()
print(f"loaded from-scratch model: {ckpt}  ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)\n")
for prompt in ["The GB10", "The Dell", "vLLM serves"]:
    ids = tok(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=40, do_sample=True, top_k=40, temperature=0.8,
                         pad_token_id=50256)
    print(f"PROMPT: {prompt!r}\n  -> {tok.decode(out[0], skip_special_tokens=True)!r}\n")

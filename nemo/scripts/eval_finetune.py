"""Before/after: OLMo-2-1B base vs base+LoRA on a SQuAD-style extractive question."""
import glob
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
BASE = "allenai/OLMo-2-0425-1B-Instruct"
adir = max(glob.glob("/workspace/proj/outputs/finetune_ckpt/epoch_*_step_*/model"),
           key=lambda p: int(p.split("_step_")[1].split("/")[0]))
tok = AutoTokenizer.from_pretrained(BASE)
ctx = ("The Dell GB10, also called DGX Spark, has 128 GB of unified LPDDR5X memory shared by the "
       "CPU and GPU, of which about 121 GB is addressable.")
q = "How much unified memory does the GB10 have?"
prompt = f"Context: {ctx}\n\nQuestion: {q}\nAnswer:"
def gen(model):
    ids = tok(prompt, return_tensors="pt")
    out = model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).eval()
print("QUESTION:", q)
print("\n[BASE OLMo-2-1B]   ", gen(base)[:200])
tuned = PeftModel.from_pretrained(base, adir).eval()
print(f"\n[+ LoRA @ {adir.split('/')[-2]}] ", gen(tuned)[:200])

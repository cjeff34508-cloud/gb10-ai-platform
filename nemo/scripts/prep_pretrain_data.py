#!/usr/bin/env python3
"""Tokenize a plain-text corpus into a nanoGPT .bin shard for NeMo AutoModel pretraining.

Writes the legacy fineweb .bin format that NanogptDataset reads:
    int32[256] header  -> [0]=20240520 (magic), [1]=1 (version), [2]=num_tokens, [3]=0
    uint16[num_tokens] tokens        (GPT-2 BPE ids; vocab 50257, fits uint16)

Usage (inside the nemo-automodel container):
    python prep_pretrain_data.py <corpus.txt> <out_dir>
"""
import os
import sys
import numpy as np

LEGACY_MAGIC = 20240520
EOT = 50256  # GPT-2 <|endoftext|>


def get_encoder():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return lambda s: enc.encode_ordinary(s)
    except Exception:
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        return lambda s: tok.encode(s)


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else "/workspace/proj/data/pretrain/corpus.txt"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/workspace/proj/data/pretrain"
    os.makedirs(out_dir, exist_ok=True)
    text = open(corpus, encoding="utf-8", errors="replace").read()
    encode = get_encoder()

    # Tokenize per line + an EOT separator so the model sees document boundaries.
    ids = []
    for line in text.splitlines():
        ids.extend(encode(line + "\n"))
        ids.append(EOT)
    toks = np.array(ids, dtype=np.uint16)

    out = os.path.join(out_dir, "train_000.bin")
    header = np.zeros(256, dtype=np.int32)
    header[0] = LEGACY_MAGIC
    header[1] = 1
    header[2] = len(toks)
    with open(out, "wb") as f:
        f.write(header.tobytes())
        f.write(toks.tobytes())
    print(f"wrote {out}: {len(toks):,} tokens ({toks.nbytes/1e6:.1f} MB) from {corpus}")


if __name__ == "__main__":
    main()

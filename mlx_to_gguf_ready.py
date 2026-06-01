#!/usr/bin/env python3
"""
mlx_to_gguf_ready.py  (v2 - shard incrementali, memory-safe per Mac 16-24GB)

Converte un modello MLX quantizzato a 4-bit (output di mlx_lm.fuse) in un
modello safetensors standard bf16, leggibile da llama.cpp/convert_hf_to_gguf.py.

Risolve due problemi tipici dei modelli MLX su Apple Silicon:
  1. Prefisso tensor 'language_model.model.' invece di 'model.'
  2. Tensor di quantizzazione MLX (weight uint32 + scales + biases)
     che llama.cpp non sa interpretare.

v2: salva a shard incrementali (~3GB ciascuno) e libera la RAM man mano,
cosi il modello bf16 completo (~48GB) non deve mai stare tutto in memoria.
Genera anche model.safetensors.index.json per il caricamento multi-shard.

Uso:
  python3 mlx_to_gguf_ready.py <input_dir> <output_dir>
"""

import sys
import os
import json
import shutil
import glob
import gc
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_LIMIT_BYTES = 3 * 1024**3  # ~3GB per shard


def dequantize_mlx(w_packed, scales, biases, bits=4, group_size=64):
    """Dequantizza un tensor MLX 4-bit impacchettato in uint32.
    peso_reale = q * scale + bias  (scale/bias condivisi per gruppo)."""
    rows, cols_packed = w_packed.shape
    values_per_uint32 = 32 // bits
    n_cols = cols_packed * values_per_uint32

    w = w_packed.to(torch.int64)
    unpacked = torch.empty((rows, n_cols), dtype=torch.int64)
    mask = (1 << bits) - 1
    for i in range(values_per_uint32):
        unpacked[:, i::values_per_uint32] = (w >> (i * bits)) & mask

    n_groups = n_cols // group_size
    assert scales.shape[1] == n_groups, (
        f"scales attesi {n_groups} gruppi, trovati {scales.shape[1]}"
    )
    scales_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
    biases_exp = biases.to(torch.float32).repeat_interleave(group_size, dim=1)
    deq = unpacked.to(torch.float32) * scales_exp + biases_exp
    return deq.to(torch.bfloat16)


def main():
    if len(sys.argv) != 3:
        print("Uso: python3 mlx_to_gguf_ready.py <input_dir> <output_dir>")
        sys.exit(1)

    in_dir = os.path.expanduser(sys.argv[1])
    out_dir = os.path.expanduser(sys.argv[2])
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(in_dir, "config.json")) as f:
        config = json.load(f)
    quant = config.get("quantization", {})
    bits = quant.get("bits", 4)
    group_size = quant.get("group_size", 64)
    print(f"Quantizzazione: bits={bits}, group_size={group_size}")

    PREFIX = "language_model."
    shards = sorted(glob.glob(os.path.join(in_dir, "*.safetensors")))
    print(f"Shard input: {len(shards)}")

    cur_tensors = {}
    cur_bytes = 0
    shard_idx = 0
    weight_map = {}
    n_dequant = n_passthrough = n_renamed = 0
    out_shards = []

    def flush_shard():
        nonlocal cur_tensors, cur_bytes, shard_idx
        if not cur_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        out_shards.append(fname)
        path = os.path.join(out_dir, fname)
        print(f"  -> scrivo {fname} ({len(cur_tensors)} tensor, "
              f"{cur_bytes/1024**3:.2f} GB)")
        save_file(cur_tensors, path, metadata={"format": "pt"})
        for name in cur_tensors:
            weight_map[name] = fname
        cur_tensors = {}
        cur_bytes = 0
        gc.collect()

    def add_tensor(name, t):
        nonlocal cur_tensors, cur_bytes
        nbytes = t.numel() * t.element_size()
        if cur_bytes + nbytes > SHARD_LIMIT_BYTES and cur_tensors:
            flush_shard()
        cur_tensors[name] = t
        cur_bytes += nbytes

    for shard in shards:
        print(f"\nProcesso input: {os.path.basename(shard)}")
        with safe_open(shard, framework="pt") as f:
            keys = list(f.keys())
            quantized_bases = {k[:-len(".scales")] for k in keys
                               if k.endswith(".scales")}

            for k in keys:
                if k.endswith(".scales") or k.endswith(".biases"):
                    continue

                new_key = k
                if new_key.startswith(PREFIX):
                    new_key = new_key[len(PREFIX):]
                    n_renamed += 1

                base = k[:-len(".weight")] if k.endswith(".weight") else None

                if base is not None and base in quantized_bases:
                    w = f.get_tensor(k)
                    s = f.get_tensor(base + ".scales")
                    b = f.get_tensor(base + ".biases")
                    deq = dequantize_mlx(w, s, b, bits, group_size)
                    add_tensor(new_key, deq)
                    del w, s, b
                    n_dequant += 1
                    if n_dequant % 50 == 0:
                        print(f"  ...{n_dequant} dequantizzati")
                else:
                    add_tensor(new_key, f.get_tensor(k))
                    n_passthrough += 1

    flush_shard()

    print(f"\n=== RIEPILOGO ===")
    print(f"Dequantizzati: {n_dequant}")
    print(f"Passthrough:   {n_passthrough}")
    print(f"Rinominati:    {n_renamed}")
    print(f"Shard output:  {len(out_shards)}")

    index = {"metadata": {}, "weight_map": weight_map}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)

    config.pop("quantization", None)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # tokenizer.json: rimuove i token speciali vuoti (<SPECIAL_XX>)
    # che Mistral riserva per usi futuri ma trapelano nell output GGUF
    tok_src = os.path.join(in_dir, "tokenizer.json")
    if os.path.exists(tok_src):
        with open(tok_src) as f:
            tok_data = json.load(f)
        before = len(tok_data.get("added_tokens", []))
        tok_data["added_tokens"] = [
            t for t in tok_data.get("added_tokens", [])
            if not t.get("content", "").startswith("<SPECIAL_")
        ]
        after = len(tok_data["added_tokens"])
        with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
            json.dump(tok_data, f, indent=2)
        print(f"Copiato: tokenizer.json (rimossi {before - after} token SPECIAL vuoti)")

    for fname in ["tokenizer_config.json", "generation_config.json",
                  "special_tokens_map.json", "tokenizer.model"]:
        src = os.path.join(in_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))
            print(f"Copiato: {fname}")

    print("\nConversione completata.")
    print(f"Ora converti in GGUF:")
    print(f"  python3 ~/llama.cpp/convert_hf_to_gguf.py {out_dir} \\")
    print(f"      --outfile {out_dir}/model-f16.gguf --outtype f16")


if __name__ == "__main__":
    main()

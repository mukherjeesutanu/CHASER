"""Run GPCR-OOD 5-fold ensemble predictions on the 19 strictly non-GPCR external PDBs using saved .pt models."""

import argparse
import glob
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
MOD_DIR = os.path.join(BASE_DIR, "models")


class FrozenMLPHead(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_chunks(seq, family, mod, tok, ckpt):
    n = len(seq)
    max_win = 1000 if family == "esm" else 1400
    if n <= max_win:
        chunks = [(0, n)]
    else:
        chunks, s = [], 0
        while s < n:
            e = min(n, s + max_win)
            chunks.append((s, e))
            if e == n:
                break
            s += max_win - 200

    n_folds = len(ckpt["folds"])
    fold_acc = np.zeros((n_folds, n), dtype=np.float64)
    wt_sum = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for cs, ce in chunks:
            sub = re.sub(r"[UZOB]", "X", seq[cs:ce])
            clen = len(sub)
            w = np.ones(clen, dtype=np.float64)
            if len(chunks) > 1:
                ramp = min(100, clen // 4)
                if cs > 0 and ramp > 0:
                    w[:ramp] = np.linspace(0.05, 1.0, ramp)
                if ce < n and ramp > 0:
                    w[-ramp:] = np.linspace(1.0, 0.05, ramp)

            if family == "prott5":
                enc = tok(" ".join(list(sub)), return_tensors="pt")
                emb = mod(**enc).last_hidden_state[0, :clen].float().numpy().astype(np.float32)
            elif family == "ankh":
                enc = tok(sub, return_tensors="pt")
                emb = mod(**enc).last_hidden_state[0, :clen].float().numpy().astype(np.float32)
            elif family == "esmc":
                ids = tok.encode(sub)
                emb = mod(torch.tensor([ids], dtype=torch.long)).embeddings[0, 1:1 + clen].float().numpy().astype(np.float32)
            else:
                enc = tok(sub, return_tensors="pt")
                emb = mod(**enc).last_hidden_state[0, 1:1 + clen].float().numpy().astype(np.float32)

            for fi, fb in enumerate(ckpt["folds"]):
                Xs = ((emb - fb["mean"]) / fb["std"]).astype(np.float32)
                m = FrozenMLPHead(Xs.shape[1], hidden=ckpt.get("mlp_hidden", 128), dropout=0.35)
                m.load_state_dict({k: v.float() for k, v in fb["state_dict"].items()})
                m.eval()
                pr = torch.sigmoid(m(torch.from_numpy(Xs))).numpy()
                fold_acc[fi, cs:ce] += pr * w
            wt_sum[cs:ce] += w

    return (fold_acc / np.maximum(wt_sum[None, :], 1e-8)).mean(axis=0).astype(np.float32)


def load_backbone(tag):
    if tag == "esm2_650m":
        mid = "facebook/esm2_t33_650M_UR50D"
        return "esm", EsmModel.from_pretrained(mid, local_files_only=True).eval(), AutoTokenizer.from_pretrained(mid, local_files_only=True)
    elif tag == "prott5_xl":
        mid = "Rostlab/prot_t5_xl_half_uniref50-enc"
        return "prott5", T5EncoderModel.from_pretrained(mid, torch_dtype=torch.float32, local_files_only=True).eval(), T5Tokenizer.from_pretrained(mid, do_lower_case=False, local_files_only=True)
    elif tag == "ankh_large":
        mid = "ElnaggarLab/ankh-large"
        return "ankh", T5EncoderModel.from_pretrained(mid, torch_dtype=torch.float32, local_files_only=True).eval(), AutoTokenizer.from_pretrained(mid, local_files_only=True)
    elif tag == "esmc_6b":
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from safetensors.torch import load_file
        snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--biohub--ESMC-6B/snapshots/*"))[0]
        idx = json.load(open(f"{snap}/model.safetensors.index.json"))
        def remap(k):
            if k.endswith("._extra_state"): return None
            nk = k[5:] if k.startswith("esmc.") else k
            if nk.startswith("lm_head."): nk = "sequence_head." + nk[len("lm_head."):]
            return nk.replace(".attn.layernorm_qkv.layer_norm_", ".attn.layernorm_qkv.0.").replace(".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight").replace(".ffn.layer_norm_", ".ffn.0.").replace(".ffn.fc1_weight", ".ffn.1.weight").replace(".ffn.fc2_weight", ".ffn.3.weight")
        sd = {}
        for fn in sorted(set(idx["weight_map"].values())):
            for k, v in load_file(f"{snap}/{fn}", device="cpu").items():
                nk = remap(k)
                if nk is not None: sd[nk] = v
        tok = get_esmc_model_tokenizers()
        mod = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False)
        mod.load_state_dict(sd, strict=True)
        return "esmc", mod.eval(), tok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ng = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    ng19 = [r for r in ng if not r.get("is_gpcr", False)]
    results = {}
    for tag in args.models:
        t0 = time.time()
        ckpt = torch.load(os.path.join(MOD_DIR, f"{tag}_mlp.pt"), map_location="cpu", weights_only=False)
        fam, mod, tok = load_backbone(tag)
        results[tag] = {}
        for r in ng19:
            p = predict_chunks(r["sequence"], fam, mod, tok, ckpt)
            results[tag][r["uniprot_id"]] = p.tolist()
        print(f"[{tag}] predicted 19 non-GPCRs in {time.time() - t0:.1f}s", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f)
    print("Wrote", args.out)

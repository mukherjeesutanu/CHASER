"""Production sequence-only & 3D-mapped cholesterol hotspot inference engine."""

import gc
import glob
import json
import os
import re
import threading
import warnings
warnings.filterwarnings("ignore")

from difflib import SequenceMatcher
import numpy as np
import requests
import torch
import torch.nn as nn
from transformers import AutoTokenizer, EsmModel, EsmTokenizer, T5EncoderModel, T5Tokenizer

from app.train_inference_bundle import FrozenMLPHead, Top2Adapter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M",
}
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYXBZOU")
CRAC_RE = re.compile(r"(?=([LV].{1,5}Y.{1,5}[RK]))")
CARC_RE = re.compile(r"(?=([RK].{1,5}[YF].{1,5}[LV]))")

MODEL_SPECS = {
    "esm2_150m_ft_top2": {
        "family": "esm",
        "label": "ESM-2 150M Finetuned (Top-2, 5-Fold Ensemble) — Recommended [~600 MB]",
        "ckpt": "esm2_150m_ft_top2.pt",
        "base": "facebook/esm2_t30_150M_UR50D",
        "description": "Fast CPU/GPU default: 5-fold Superfamily-Out Top-2 blocks (Atlas OOF ROC-AUC ~0.911).",
    },
    "ankh_large_mlp": {
        "family": "ankh",
        "label": "Ankh-Large (1.2B Encoder, 5-Fold MLP) [16+ GB RAM / GPU]",
        "ckpt": "ankh_large_mlp.pt",
        "base": "ElnaggarLab/ankh-large",
        "description": "Top-performing span-denoising architecture in benchmark (heavy CPU / fast T4 GPU).",
    },
    "prott5_xl_mlp": {
        "family": "prott5",
        "label": "ProtT5-XL (1.2B Encoder, 5-Fold MLP) [16+ GB RAM / GPU]",
        "ckpt": "prott5_xl_mlp.pt",
        "base": "Rostlab/prot_t5_xl_half_uniref50-enc",
        "description": "Rostlab ProtT5-XL UniRef50 encoder (strongest zero-shot contrast + GPCR generalization).",
    },
    "esm2_650m_mlp": {
        "family": "esm",
        "label": "ESM-2 650M (5-Fold MLP Ensemble) [16 GB RAM / GPU]",
        "ckpt": "esm2_650m_mlp.pt",
        "base": "facebook/esm2_t33_650M_UR50D",
        "description": "33-layer Evolutionary Scale encoder (strong CB1 crystal & LF-TM sensitivity).",
    },
    "esm2_150m_joint_mlp": {
        "family": "esm",
        "label": "ESM-2 150M Joint GPCR + Non-GPCR (5-Fold MLP) [~600 MB]",
        "ckpt": "esm2_150m_joint_mlp.pt",
        "base": "facebook/esm2_t30_150M_UR50D",
        "description": "Trained jointly on 55 Class A GPCRs + 23 non-Class-A TM proteins (transporters, channels).",
    },
    "esm2_150m_mlp": {
        "family": "esm",
        "label": "ESM-2 150M Frozen Probe (5-Fold MLP Ensemble) [~600 MB]",
        "ckpt": "esm2_150m_mlp.pt",
        "base": "facebook/esm2_t30_150M_UR50D",
        "description": "Fast frozen-backbone probe trained on 55 Class A GPCRs (Atlas OOF ROC-AUC 0.8935).",
    },
    "esm2_8m_mlp": {
        "family": "esm",
        "label": "ESM-2 8M Ultra-Fast CPU (5-Fold MLP) [~30 MB]",
        "ckpt": "esm2_8m_mlp.pt",
        "base": "facebook/esm2_t6_8M_UR50D",
        "description": "Lightweight 6-layer model for sub-second screening on any laptop.",
    },
    "esmc_6b_mlp": {
        "family": "esmc",
        "label": "ESMC-6B (6B EvolutionaryScale, 5-Fold MLP) [Requires 24+ GB RAM/GPU]",
        "ckpt": "esmc_6b_mlp.pt",
        "base": "EvolutionaryScale/esmc-6b",
        "description": "6-billion-parameter ESM Cambrian model (best strict non-GPCR transfer; needs >=24 GB RAM/VRAM).",
    },
}


def parse_fasta_or_raw(text: str):
    """Parse FASTA (1 or more entries) or raw single sequence into list of (header, clean_seq)."""
    text = (text or "").strip()
    if not text:
        return []
    entries = []
    if ">" in text:
        cur_name, cur_seq = None, []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    s = re.sub(r"[^A-Za-z]", "", "".join(cur_seq)).upper()
                    if s:
                        entries.append((cur_name, s))
                cur_name = line[1:].strip() or f"Sequence_{len(entries) + 1}"
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_name is not None:
            s = re.sub(r"[^A-Za-z]", "", "".join(cur_seq)).upper()
            if s:
                entries.append((cur_name, s))
    else:
        s = re.sub(r"[^A-Za-z]", "", text).upper()
        if s:
            entries.append(("Query_Sequence", s))
    # Replace non-standard unknown residues cleanly for ESM tokenizer
    cleaned = []
    for name, seq in entries:
        seq2 = "".join(ch if ch in "ACDEFGHIKLMNPQRSTVWY" else "X" for ch in seq)
        cleaned.append((name, seq2))
    return cleaned


def compute_kd_tm(seq: str):
    kd_res = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    kd_win19 = np.array([kd_res[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32)
    in_tm = kd_win19 > 0.0
    return kd_res, kd_win19, in_tm


def scan_crac_carc(seq: str):
    tags = [[] for _ in range(len(seq))]
    crac_spans, carc_spans = [], []
    for m in CRAC_RE.finditer(seq):
        s, e = m.start(1), m.end(1)
        crac_spans.append((s + 1, e, m.group(1)))
        for idx in range(s, e):
            tags[idx].append("CRAC")
    for m in CARC_RE.finditer(seq):
        s, e = m.start(1), m.end(1)
        carc_spans.append((s + 1, e, m.group(1)))
        for idx in range(s, e):
            tags[idx].append("CARC")
    labels = ["+".join(sorted(set(t))) if t else "" for t in tags]
    return labels, crac_spans, carc_spans


def extract_pdb_chains(pdb_text: str):
    """Extract ordered CA residue list [(chain, resseq_str, aa1)] per chain from PDB text."""
    chains = {}
    seen = set()
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        resn = line[17:20].strip()
        aa1 = AA3TO1.get(resn)
        if not aa1:
            continue
        ch = line[21].strip() or "_"
        resseq = line[22:27].strip()  # includes insertion code if any
        key = (ch, resseq)
        if key in seen:
            continue
        seen.add(key)
        chains.setdefault(ch, []).append((resseq, aa1))
    return chains


def map_scores_to_pdb(pdb_text: str, query_seq: str, probs: np.ndarray, chain_id: str = None):
    """Align query sequence onto target PDB chain sequence and rewrite B-factors as prob*100."""
    chains = extract_pdb_chains(pdb_text)
    if not chains:
        return None
    if not chain_id or chain_id not in chains:
        # Pick chain with highest sequence similarity * overlap length
        best_ch, best_score = None, -1
        for ch, reslist in chains.items():
            cseq = "".join(aa for _, aa in reslist)
            sm = SequenceMatcher(None, query_seq, cseq, autojunk=False)
            sc = sum(b.size for b in sm.get_matching_blocks())
            if sc > best_score:
                best_score = sc
                best_ch = ch
        chain_id = best_ch

    reslist = chains[chain_id]
    pdb_seq = "".join(aa for _, aa in reslist)
    sm = SequenceMatcher(None, query_seq, pdb_seq, autojunk=False)
    pdb_res_score = {}
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace"):
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                if tag == "equal" or query_seq[i1 + k] == pdb_seq[j1 + k]:
                    rkey = reslist[j1 + k][0]
                    pdb_res_score[rkey] = float(probs[i1 + k]) * 100.0
                    matched += 1

    out_lines = []
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  ") or (line.startswith("HETATM") and line[17:20].strip() in AA3TO1):
            ch = line[21].strip() or "_"
            resseq = line[22:27].strip()
            bf = pdb_res_score.get(resseq, 0.0) if ch == chain_id else 0.0
            padded = line.ljust(66)
            new_line = padded[:60] + f"{bf:6.2f}" + padded[66:]
            out_lines.append(new_line.rstrip())
        else:
            out_lines.append(line)

    return {
        "chain_id": chain_id,
        "available_chains": list(chains.keys()),
        "matched_residues": matched,
        "pdb_chain_length": len(reslist),
        "pdb_annotated": "\n".join(out_lines) + "\n",
    }


def fetch_uniprot(accession: str):
    acc = accession.strip().upper()
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    r = requests.get(url, timeout=15)
    if r.status_code != 200 or ">" not in r.text:
        raise ValueError(f"UniProt accession '{acc}' not found (HTTP {r.status_code}).")
    entries = parse_fasta_or_raw(r.text)
    if not entries:
        raise ValueError(f"Empty FASTA returned for UniProt '{acc}'.")
    name, seq = entries[0]

    # Try AlphaFold DB for an optional WT 3D structure
    pdb_text = None
    try:
        af = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=10)
        if af.status_code == 200 and af.json():
            pdb_url = af.json()[0].get("pdbUrl")
            if pdb_url:
                pr = requests.get(pdb_url, timeout=15)
                if pr.status_code == 200 and "ATOM  " in pr.text:
                    pdb_text = pr.text
    except Exception:
        pdb_text = None
    return name, seq, pdb_text


def fetch_rcsb_pdb(pdb_id: str, preferred_chain: str = None):
    pid = pdb_id.strip().upper()[:4]
    url = f"https://files.rcsb.org/download/{pid}.pdb"
    r = requests.get(url, timeout=20)
    if r.status_code != 200 or "ATOM  " not in r.text:
        raise ValueError(f"RCSB PDB '{pid}' not found or no legacy PDB coordinates available.")
    chains = extract_pdb_chains(r.text)
    if not chains:
        raise ValueError(f"No standard amino-acid CA chains parsed in PDB '{pid}'.")
    ch = preferred_chain if preferred_chain in chains else max(chains.keys(), key=lambda k: len(chains[k]))
    seq = "".join(aa for _, aa in chains[ch])
    return f"PDB:{pid}_{ch}", seq, r.text, ch


class HotspotEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._base_models = {}
        self._ckpts = {}
        self._ft_adapters = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _evict_other_backbones(self, keep_id: str):
        # Keep at most 1 heavy backbone in RAM/VRAM to prevent OOM on 16 GB HF Spaces
        stale = [k for k in self._base_models if k != keep_id]
        for k in stale:
            del self._base_models[k]
        if stale:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _load_esmc(self, base_id: str):
        try:
            from esm.models.esmc import ESMC
            from esm.tokenization import get_esmc_model_tokenizers
            from safetensors.torch import load_file
        except Exception as e:
            raise RuntimeError(f"ESMC-6B requires `esm` and `safetensors` packages: {e}")
        # Prefer local cached biohub snapshot if present, otherwise EvolutionaryScale/esmc-6b
        snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--biohub--ESMC-6B/snapshots/*"))
        if not snaps:
            snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--EvolutionaryScale--esmc-6b/snapshots/*"))
        if snaps and os.path.exists(f"{snaps[0]}/model.safetensors.index.json"):
            snap = snaps[0]
            idx = json.load(open(f"{snap}/model.safetensors.index.json"))

            def remap(k):
                if k.endswith("._extra_state"):
                    return None
                nk = k[5:] if k.startswith("esmc.") else k
                if nk.startswith("lm_head."):
                    nk = "sequence_head." + nk[len("lm_head."):]
                nk = nk.replace(".attn.layernorm_qkv.layer_norm_", ".attn.layernorm_qkv.0.")
                nk = nk.replace(".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight")
                nk = nk.replace(".ffn.layer_norm_", ".ffn.0.")
                nk = nk.replace(".ffn.fc1_weight", ".ffn.1.weight")
                nk = nk.replace(".ffn.fc2_weight", ".ffn.3.weight")
                return nk

            sd = {}
            for fn in sorted(set(idx["weight_map"].values())):
                for k, v in load_file(f"{snap}/{fn}", device="cpu").items():
                    nk = remap(k)
                    if nk is not None:
                        sd[nk] = v
            tok = get_esmc_model_tokenizers()
            mod = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False)
            mod.load_state_dict(sd, strict=True)
        else:
            mod = ESMC.from_pretrained("esmc_6b")
            tok = mod.tokenizer
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        mod = mod.to(device=self.device, dtype=dtype).eval()
        return tok, mod

    def _get_base(self, base_id: str, family: str):
        self._evict_other_backbones(base_id)
        if base_id not in self._base_models:
            if family == "esmc":
                self._base_models[base_id] = self._load_esmc(base_id)
            elif family == "prott5":
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                try:
                    tok = T5Tokenizer.from_pretrained(base_id, do_lower_case=False, local_files_only=True)
                    mod = T5EncoderModel.from_pretrained(base_id, torch_dtype=dtype, local_files_only=True)
                except Exception:
                    tok = T5Tokenizer.from_pretrained(base_id, do_lower_case=False)
                    mod = T5EncoderModel.from_pretrained(base_id, torch_dtype=dtype)
                self._base_models[base_id] = (tok, mod.to(self.device).eval())
            elif family == "ankh":
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                try:
                    tok = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
                    mod = T5EncoderModel.from_pretrained(base_id, torch_dtype=dtype, local_files_only=True)
                except Exception:
                    tok = AutoTokenizer.from_pretrained(base_id)
                    mod = T5EncoderModel.from_pretrained(base_id, torch_dtype=dtype)
                self._base_models[base_id] = (tok, mod.to(self.device).eval())
            else:
                dtype = torch.float16 if (self.device == "cuda" and "650M" in base_id) else torch.float32
                try:
                    tok = EsmTokenizer.from_pretrained(base_id, local_files_only=True)
                    mod = EsmModel.from_pretrained(base_id, torch_dtype=dtype, local_files_only=True)
                except Exception:
                    tok = EsmTokenizer.from_pretrained(base_id)
                    mod = EsmModel.from_pretrained(base_id, torch_dtype=dtype)
                self._base_models[base_id] = (tok, mod.to(self.device).eval())
        return self._base_models[base_id]

    def _get_ckpt(self, model_key: str):
        if model_key not in self._ckpts:
            spec = MODEL_SPECS[model_key]
            path = os.path.join(MOD_DIR, spec["ckpt"])
            if not os.path.exists(path):
                raise FileNotFoundError(f"Checkpoint not found for '{model_key}': {path}")
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            self._ckpts[model_key] = ckpt
            if ckpt["kind"] == "ft_top2_5fold":
                _, mod = self._get_base(spec["base"], spec["family"])
                adapters = []
                for sd in ckpt["folds"]:
                    ad = Top2Adapter(mod, start_layer=ckpt["start_layer"])
                    ad.load_state_dict({k: v.float() for k, v in sd.items()})
                    ad.to(self.device).eval()
                    adapters.append(ad)
                self._ft_adapters[model_key] = adapters
        return self._ckpts[model_key]

    def _window_chunks(self, n: int, max_len: int = 1000, overlap: int = 200):
        if n <= max_len:
            return [(0, n)]
        chunks = []
        step = max_len - overlap
        start = 0
        while start < n:
            end = min(n, start + max_len)
            chunks.append((start, end))
            if end == n:
                break
            start += step
        return chunks

    def predict_sequence(self, seq: str, model_key: str = "esm2_150m_ft_top2", threshold: float = 0.50):
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown model_key '{model_key}'.")

        n = len(seq)
        with self._lock:
            spec = MODEL_SPECS[model_key]
            family = spec["family"]
            ckpt = self._get_ckpt(model_key)
            tok, base_mod = self._get_base(spec["base"], family)

            max_win = 1000 if family == "esm" else 1400
            chunks = self._window_chunks(n, max_len=max_win, overlap=200)
            n_folds = len(ckpt["folds"])
            fold_acc = np.zeros((n_folds, n), dtype=np.float64)
            zs_acc = np.zeros(n, dtype=np.float64)
            wt_sum = np.zeros(n, dtype=np.float64)

            zs_info = ckpt.get("zs_contrast")
            zs_dir = torch.from_numpy(zs_info["direction"]).float() if zs_info else None

            with torch.no_grad():
                for c_start, c_end in chunks:
                    sub = seq[c_start:c_end]
                    clen = len(sub)

                    w = np.ones(clen, dtype=np.float64)
                    if len(chunks) > 1:
                        ramp = min(100, clen // 4)
                        if c_start > 0 and ramp > 0:
                            w[:ramp] = np.linspace(0.05, 1.0, ramp)
                        if c_end < n and ramp > 0:
                            w[-ramp:] = np.linspace(1.0, 0.05, ramp)

                    if ckpt["kind"] == "ft_top2_5fold":
                        inp = {k: v.to(self.device) for k, v in tok(sub, return_tensors="pt").items()}
                        B, L = inp["input_ids"].shape
                        start_layer = ckpt["start_layer"]
                        h = base_mod.embeddings(inp["input_ids"])
                        ext_m = base_mod.get_extended_attention_mask(inp["attention_mask"], (B, L))
                        for li in range(start_layer):
                            out = base_mod.encoder.layer[li](h, attention_mask=ext_m)
                            h = out[0] if isinstance(out, tuple) else out
                        for fi, ad in enumerate(self._ft_adapters[model_key]):
                            logits = ad(h.clone(), ext_m)[0, 1:1 + clen]
                            pr = torch.sigmoid(logits).detach().cpu().numpy()
                            fold_acc[fi, c_start:c_end] += pr * w

                        h_zs = h.clone()
                        for li in range(start_layer, len(base_mod.encoder.layer)):
                            out = base_mod.encoder.layer[li](h_zs, attention_mask=ext_m)
                            h_zs = out[0] if isinstance(out, tuple) else out
                        if base_mod.encoder.emb_layer_norm_after is not None:
                            h_zs = base_mod.encoder.emb_layer_norm_after(h_zs)
                        emb = h_zs[0, 1:1 + clen].float().cpu()
                    else:
                        if family == "prott5":
                            enc = {k: v.to(self.device) for k, v in tok(" ".join(list(sub)), return_tensors="pt").items()}
                            emb = base_mod(**enc).last_hidden_state[0, :clen].float().cpu()
                        elif family == "ankh":
                            enc = {k: v.to(self.device) for k, v in tok(sub, return_tensors="pt").items()}
                            emb = base_mod(**enc).last_hidden_state[0, :clen].float().cpu()
                        elif family == "esmc":
                            ids = tok.encode(sub)
                            out = base_mod(torch.tensor([ids], dtype=torch.long, device=self.device))
                            emb = out.embeddings[0, 1:1 + clen].float().cpu()
                        else:
                            enc = {k: v.to(self.device) for k, v in tok(sub, return_tensors="pt").items()}
                            emb = base_mod(**enc).last_hidden_state[0, 1:1 + clen].float().cpu()

                        emb_np = emb.numpy().astype(np.float32)
                        for fi, fb in enumerate(ckpt["folds"]):
                            Xs = ((emb_np - fb["mean"]) / fb["std"]).astype(np.float32)
                            m = FrozenMLPHead(Xs.shape[1], hidden=ckpt.get("mlp_hidden", 128), dropout=0.35)
                            m.load_state_dict({k: v.float() for k, v in fb["state_dict"].items()})
                            m.eval()
                            pr = torch.sigmoid(m(torch.from_numpy(Xs))).numpy()
                            fold_acc[fi, c_start:c_end] += pr * w

                    if zs_dir is not None:
                        z_raw = (emb @ zs_dir).numpy()
                        z_std = (z_raw - zs_info["score_mean"]) / zs_info["score_std"]
                        zs_acc[c_start:c_end] += z_std * w

                    wt_sum[c_start:c_end] += w

            fold_probs = fold_acc / np.maximum(wt_sum[None, :], 1e-8)
            zs_scores = zs_acc / np.maximum(wt_sum, 1e-8)
            p_mean = fold_probs.mean(axis=0)
            p_std = fold_probs.std(axis=0)

        kd_res, kd_win19, in_tm = compute_kd_tm(seq)
        motif_tags, crac_spans, carc_spans = scan_crac_carc(seq)

        ranks = np.empty(n, dtype=np.int64)
        ranks[np.argsort(-p_mean, kind="mergesort")] = np.arange(1, n + 1)

        residues = []
        for i in range(n):
            residues.append({
                "pos": i + 1,
                "aa": seq[i],
                "prob": round(float(p_mean[i]), 4),
                "std": round(float(p_std[i]), 4),
                "rank": int(ranks[i]),
                "zs_contrast": round(float(zs_scores[i]), 3),
                "kd_win19": round(float(kd_win19[i]), 3),
                "in_tm": bool(in_tm[i]),
                "motif": motif_tags[i],
                "is_hotspot": bool(p_mean[i] >= threshold),
            })

        # Group predicted hotspots into spatial sequence clusters (gap <= 4 aa)
        hs_idx = [i for i in range(n) if p_mean[i] >= threshold]
        clusters = []
        if hs_idx:
            cur = [hs_idx[0]]
            for idx in hs_idx[1:]:
                if idx - cur[-1] <= 4:
                    cur.append(idx)
                else:
                    clusters.append(cur)
                    cur = [idx]
            clusters.append(cur)

        cluster_rows = []
        for cid, idxs in enumerate(clusters, 1):
            pk = max(idxs, key=lambda k: p_mean[k])
            cluster_rows.append({
                "cluster_id": cid,
                "range": f"{idxs[0] + 1}-{idxs[-1] + 1}",
                "n_hotspots": len(idxs),
                "peak_res": f"{seq[pk]}{pk + 1}",
                "peak_prob": round(float(p_mean[pk]), 4),
                "mean_prob": round(float(p_mean[idxs].mean()), 4),
                "tm_fraction": round(float(in_tm[idxs].mean()), 2),
                "segment_seq": seq[idxs[0]:idxs[-1] + 1],
            })
        cluster_rows.sort(key=lambda c: -c["peak_prob"])

        # TM segments summary
        tm_segments = []
        in_seg = False
        seg_s = 0
        for i, flag in enumerate(in_tm):
            if flag and not in_seg:
                in_seg, seg_s = True, i
            elif not flag and in_seg:
                in_seg = False
                if i - seg_s >= 7:
                    tm_segments.append([seg_s + 1, i])
        if in_seg and n - seg_s >= 7:
            tm_segments.append([seg_s + 1, n])

        top_idx = np.argsort(-p_mean)[:min(25, n)]
        top_residues = [residues[i] for i in top_idx]

        return {
            "length": n,
            "model_key": model_key,
            "model_label": spec["label"],
            "model_metrics": ckpt.get("metrics", {}),
            "threshold": threshold,
            "n_predicted_hotspots": len(hs_idx),
            "n_tm_residues": int(in_tm.sum()),
            "tm_segments": tm_segments,
            "n_crac": len(crac_spans),
            "n_carc": len(carc_spans),
            "crac_spans": crac_spans,
            "carc_spans": carc_spans,
            "top_peak": residues[int(np.argmax(p_mean))],
            "clusters": cluster_rows,
            "top_residues": top_residues,
            "residues": residues,
            "_raw_probs": p_mean,
        }


def get_builtin_examples():
    """Return curated benchmark examples from local data/ and outputs/."""
    examples = {}
    # 1. CB1 (7FEE) from champ_7fee.json + local PDB
    champ_path = os.path.join(OUT_DIR, "champ_7fee.json")
    pdb_7fee = os.path.join(DATA_DIR, "champ_7fee", "7fee_fixed.pdb")
    if os.path.exists(champ_path):
        c = json.load(open(champ_path))
        seq = "".join(AA3TO1.get(rn, "X") for rn in c["resnames"])
        examples["cb1_7fee"] = {
            "id": "cb1_7fee",
            "title": "Human CB1 (7FEE — CHAMP MD Benchmark)",
            "name": "CB1_7FEE_human",
            "sequence": seq,
            "pdb_text": open(pdb_7fee).read() if os.path.exists(pdb_7fee) else None,
            "chain_id": None,
            "known_sites_note": "22 CHAMP kinetic outliers (peak persistence I243^4.52 = 28.8 ns; W241^4.50, L165^2.52, CLR 1201/1202).",
        }

    # 2. Human SERT (7LIA) from sert_benchmark.json + local PDB
    sert_path = os.path.join(OUT_DIR, "sert_benchmark.json")
    pdb_7lia = os.path.join(DATA_DIR, "sert", "7LIA.pdb")
    if os.path.exists(sert_path):
        sb = json.load(open(sert_path))
        seq = sb["seq_7lia"]
        examples["sert_7lia"] = {
            "id": "sert_7lia",
            "title": "Human SERT (7LIA — Non-GPCR OOD Case Study)",
            "name": "SERT_7LIA_human",
            "sequence": seq,
            "pdb_text": open(pdb_7lia).read() if os.path.exists(pdb_7lia) else None,
            "chain_id": "A",
            "known_sites_note": "12-TM LeuT fold harboring crystallographic CHOL1 (TM1a/5/7) and CHOL3 (TM12) allosteric sites.",
        }

    # 3. Human 5-HT1A WT (P08908) & b2AR (P07550) from atlas_uniprot_full.json
    wt_path = os.path.join(OUT_DIR, "atlas_uniprot_full.json")
    if os.path.exists(wt_path):
        wt = json.load(open(wt_path))
        wt_by_uid = {r["uniprot_id"]: r for r in wt}
        if "P08908" in wt_by_uid:
            r = wt_by_uid["P08908"]
            examples["wt_5ht1a"] = {
                "id": "wt_5ht1a",
                "title": "Human 5-HT1A WT (P08908 — Full-Length Serotonin Receptor)",
                "name": "5HT1A_P08908_WT",
                "sequence": r["sequence"],
                "pdb_text": None,
                "chain_id": None,
                "known_sites_note": "Full-length 422-aa WT serotonin 1A receptor (Sengupta & Chattopadhyay cholesterol benchmark).",
            }
        if "P07550" in wt_by_uid:
            r = wt_by_uid["P07550"]
            examples["wt_b2ar"] = {
                "id": "wt_b2ar",
                "title": "Human β2AR WT (P07550 — Classic CCM Receptor)",
                "name": "ADRB2_P07550_WT",
                "sequence": r["sequence"],
                "pdb_text": None,
                "chain_id": None,
                "known_sites_note": "Full-length 413-aa β2-adrenergic receptor (classic TM1-4 Cholesterol Consensus Motif).",
            }
    return examples

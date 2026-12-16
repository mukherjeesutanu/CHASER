"""FastAPI web server for CholHotspot-pLM."""

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.predictor import (
    MODEL_SPECS,
    HotspotEngine,
    fetch_rcsb_pdb,
    fetch_uniprot,
    get_builtin_examples,
    map_scores_to_pdb,
    parse_fasta_or_raw,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")

app = FastAPI(
    title="CHASER — CHolesterol Affinity Site Estimation from Representations",
    description="Sequence-only cholesterol-binding hotspot predictor across 6 protein language model families.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

ENGINE = HotspotEngine()
EXAMPLES = get_builtin_examples()


class PredictRequest(BaseModel):
    input_mode: str = "sequence"  # sequence | uniprot | pdb_id | example
    sequence_text: Optional[str] = ""
    uniprot_id: Optional[str] = ""
    pdb_id: Optional[str] = ""
    chain_id: Optional[str] = ""
    example_id: Optional[str] = ""
    pdb_text: Optional[str] = ""
    model_key: str = "esm2_150m_ft_top2"
    threshold: float = 0.50


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/meta")
def api_meta():
    from app.predictor import MOD_DIR
    models = []
    for k, v in MODEL_SPECS.items():
        if os.path.exists(os.path.join(MOD_DIR, v["ckpt"])):
            models.append({
                "key": k,
                "label": v["label"],
                "description": v["description"],
            })
    examples = []
    for eid, ex in EXAMPLES.items():
        examples.append({
            "id": eid,
            "title": ex["title"],
            "length": len(ex["sequence"]),
            "has_pdb": bool(ex.get("pdb_text")),
            "known_sites_note": ex.get("known_sites_note", ""),
        })
    return {"models": models, "examples": examples}


@app.get("/api/example/{ex_id}")
def api_example(ex_id: str):
    if ex_id not in EXAMPLES:
        raise HTTPException(status_code=404, detail=f"Unknown example '{ex_id}'")
    ex = EXAMPLES[ex_id]
    return {
        "id": ex_id,
        "title": ex["title"],
        "name": ex["name"],
        "fasta": f">{ex['name']}\n{ex['sequence']}",
        "has_pdb": bool(ex.get("pdb_text")),
        "chain_id": ex.get("chain_id") or "",
        "known_sites_note": ex.get("known_sites_note", ""),
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    threshold = float(max(0.05, min(0.95, req.threshold)))
    pdb_text = (req.pdb_text or "").strip() or None
    chain_id = (req.chain_id or "").strip() or None
    known_note = ""
    seq_name = "Query_Sequence"

    try:
        if req.input_mode == "example":
            eid = (req.example_id or "").strip()
            if eid not in EXAMPLES:
                raise ValueError(f"Unknown built-in example '{eid}'.")
            ex = EXAMPLES[eid]
            seq_name = ex["name"]
            seq = ex["sequence"]
            if pdb_text is None:
                pdb_text = ex.get("pdb_text")
            if chain_id is None:
                chain_id = ex.get("chain_id")
            known_note = ex.get("known_sites_note", "")

        elif req.input_mode == "uniprot":
            acc = (req.uniprot_id or "").strip()
            if not acc:
                raise ValueError("Please enter a UniProt accession (e.g., P08908 or P31645).")
            seq_name, seq, af_pdb = fetch_uniprot(acc)
            if pdb_text is None and af_pdb:
                pdb_text = af_pdb
                known_note = f"Fetched WT sequence from UniProt ({acc.upper()}) and WT 3D model from AlphaFold DB."
            else:
                known_note = f"Fetched WT sequence from UniProt ({acc.upper()})."

        elif req.input_mode == "pdb_id":
            pid = (req.pdb_id or "").strip()
            if not pid:
                raise ValueError("Please enter a 4-character RCSB PDB ID (e.g., 7FEE or 2RH1).")
            seq_name, seq, fetched_pdb, auto_ch = fetch_rcsb_pdb(pid, preferred_chain=chain_id)
            pdb_text = fetched_pdb
            chain_id = auto_ch
            known_note = f"Fetched structure {pid.upper()} chain {chain_id} from RCSB PDB."

        else:
            entries = parse_fasta_or_raw(req.sequence_text or "")
            if not entries:
                raise ValueError("Please paste a valid protein amino-acid sequence or FASTA.")
            seq_name, seq = entries[0]

        if len(seq) < 20:
            raise ValueError("Sequence must contain at least 20 amino acid residues.")
        if len(seq) > 4000:
            raise ValueError("Sequence exceeds 4,000-residue interactive web limit; use predict_cli.py for ultra-long sequences.")

        pred = ENGINE.predict_sequence(seq, model_key=req.model_key, threshold=threshold)
        raw_probs = pred.pop("_raw_probs")

        pdb_info = None
        if pdb_text:
            pdb_info = map_scores_to_pdb(pdb_text, seq, raw_probs, chain_id=chain_id)

        return {
            "name": seq_name,
            "sequence": seq,
            "known_sites_note": known_note,
            "pdb_info": pdb_info,
            **pred,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

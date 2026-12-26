"""Grounded retrieval with deterministic local workflow and optional LLM synthesis."""
import json, os, re, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import httpx
from .llm import synthesize

DOCS = json.loads((Path(__file__).resolve().parents[1]/"knowledge/playbook.json").read_text())

@lru_cache(maxsize=1)
def lexical():
    vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
    matrix=vectorizer.fit_transform([d["title"]+" "+d["text"] for d in DOCS])
    return vectorizer,matrix

@lru_cache(maxsize=1)
def semantic():
    import torch
    from transformers import AutoTokenizer, AutoModel
    name=os.getenv("EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2")
    # Explicit opt-in; uses only pre-downloaded local files.
    tok=AutoTokenizer.from_pretrained(name, local_files_only=True)
    model=AutoModel.from_pretrained(name,local_files_only=True).eval()
    def encode(texts):
        batch=tok(texts,padding=True,truncation=True,max_length=256,return_tensors="pt")
        with torch.no_grad():
            h=model(**batch).last_hidden_state
            mask=batch["attention_mask"].unsqueeze(-1)
            v=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(v,dim=1).cpu().numpy()
    return encode,encode([d["title"]+" "+d["text"] for d in DOCS])

def retrieve(question,k=3):
    v,m=lexical()
    ranks=cosine_similarity(v.transform([question]),m)[0]
    mode="TF-IDF"
    if os.getenv("RAG_MODE","lexical")=="hybrid":
        try:
            enc,emb=semantic()
            ranks=.45*ranks+.55*(emb@enc([question])[0])
            mode="TF-IDF + transformer embeddings"
        except (ImportError,OSError,ValueError,RuntimeError):
            mode="TF-IDF (semantic model unavailable)"
    ids=[i for i in np.argsort(-ranks,kind="stable")[:k] if ranks[i]>.035]
    return [{**DOCS[i],"similarity":round(float(ranks[i]),3)} for i in ids],mode

def case_context(case):
    return {"risk_priority":case["priority"],"synthetic_model_score":case["score"],
            "account_age_days":case["account_age_days"],"attempts_24h":case["attempts_24h"],
            "failed_attempts_24h":case["failed_attempts_24h"],"address_mismatch":bool(case["address_mismatch"]),
            "shared_device_accounts":case["shared_device_accounts"],"shared_destination_accounts":case["shared_destination_accounts"],
            "positive_model_drivers":[d["feature"] for d in case["drivers"]]}

def answer(question,case,use_llm=False):
    started=time.perf_counter()
    ctx=case_context(case)
    # Retrieval is driven by the question; case data is supplied separately.
    query=question
    if question.strip().lower() in ('what should i review first?','what should i review first'):
        query='suspicious payment triage prioritize manual review'
    docs,mode=retrieve(query)
    trace=[{"step":"Inspect case","detail":"Risk score and non-identifying features"},
           {"step":"Inspect relationships","detail":f"{ctx['shared_device_accounts']} device-linked and {ctx['shared_destination_accounts']} destination-linked accounts"},
           {"step":"Retrieve guidance","detail":f"{mode}; {len(docs)} references"}]
    lines=[f"{ctx['risk_priority']} review priority (synthetic-trained model score {ctx['synthetic_model_score']:.2%}). This is not a fraud verdict."]
    if ctx["positive_model_drivers"]:
        lines.append("Model signals: "+", ".join(ctx["positive_model_drivers"])+".")
    if not docs:
        lines.append("I could not find relevant playbook evidence for that question. Ask about payment review, linked entities, disputes, refunds or privacy.")
    for d in docs:
        lines.append(f"[{d['id']}] {d['text']}")
    response="\n\n".join(lines)
    used=False
    status="Local grounded response"
    tokens=0
    if use_llm:
        key=os.getenv("LLM_API_KEY")
        if key and os.getenv("ENABLE_EXTERNAL_LLM")=="1" and docs:
            try:
                response,called,tokens=synthesize(question,ctx,docs,key)
                used=True
                status="LLM tool-call synthesis (citation IDs validated; review claims)"
                trace.append({"step":"Agent tools","detail":", ".join(called)})
            except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError):
                status="External synthesis failed; local guidance returned"
        else: status="External LLM disabled, unconfigured or no relevant evidence; local guidance returned"
    trace.append({"step":"Compose review guidance","detail":status})
    return {"answer":response,"sources":docs,"trace":trace,"model_used":used,
            "retrieval_mode":mode,"provider_reported_tokens":tokens if used else None,"latency_ms":round((time.perf_counter()-started)*1000,1)}

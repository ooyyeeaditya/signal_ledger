from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime,timezone
from typing import Literal
import csv, io, json, re, math, os, sqlite3
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator
from . import db,rag
from backend.ml.risk import trained,score_rows

ROOT=Path(__file__).resolve().parents[2]
TOKEN=re.compile(r"^[A-Za-z0-9_-]{1,40}$")
COLS=["transaction_id","account_id","device_id","destination_id","amount_usd","account_age_days","attempts_24h","failed_attempts_24h","address_mismatch"]
def now(): return datetime.now(timezone.utc).isoformat()

@asynccontextmanager
async def lifespan(app):
    db.init(); trained(); yield
app=FastAPI(title="SignalLedger",version="1.0",lifespan=lifespan)

class Transaction(BaseModel):
    transaction_id:str
    account_id:str
    device_id:str
    destination_id:str
    amount_usd:float=Field(gt=0,le=1000000,allow_inf_nan=False)
    account_age_days:int=Field(ge=0,le=40000)
    attempts_24h:int=Field(ge=1,le=10000)
    failed_attempts_24h:int=Field(ge=0,le=10000)
    address_mismatch:int=Field(ge=0,le=1)
    @field_validator("transaction_id","account_id","device_id","destination_id")
    @classmethod
    def token(cls,v):
        if not TOKEN.fullmatch(v) or re.fullmatch(r"\d{12,}",v):
            raise ValueError("Use short pseudonymous token IDs, not card numbers or personal data")
        return v
    @model_validator(mode="after")
    def check(self):
        if self.failed_attempts_24h>self.attempts_24h: raise ValueError("Failed attempts cannot exceed attempts")
        return self
class ImportBody(BaseModel):
    csv_text:str=Field(min_length=1,max_length=1_000_000)
class Review(BaseModel):
    disposition:Literal["Open","Reviewed","Needs follow-up"]
    note:str=Field(min_length=1,max_length=1000)
class Ask(BaseModel):
    question:str=Field(min_length=3,max_length=400)
    use_llm:bool=False
def cases(source): return score_rows(db.rows(source))
def find_case(tid):
    with db.connect() as c:
        r=c.execute("SELECT source FROM tx WHERE transaction_id=?",(tid,)).fetchone()
    if not r: raise HTTPException(404,"Transaction not found")
    items=cases(r["source"])
    return next(i for i in items if i["transaction_id"]==tid),items

@app.get("/api/health")
def health(): return {"ok":True}
@app.get("/api/cases")
def all_cases(source:Literal["demo","import"]="demo"):
    items=cases(source)
    return {"source":source,"cases":items,
        "summary":{"total":len(items),"high":sum(i["priority"]=="High" for i in items),
                   "open":sum(i["disposition"]!="Reviewed" for i in items),
                   "reviewed":sum(i["disposition"]=="Reviewed" for i in items),
                   "flagged_value":round(sum(i["amount_usd"] for i in items if i["priority"]=="High"),2)}}
@app.get("/api/cases/{tid}")
def detail(tid:str):
    case,items=find_case(tid)
    linked=[{"transaction_id":i["transaction_id"],"account_id":i["account_id"],"score":i["score"],
             "amount_usd":i["amount_usd"],"reasons":[name for name,field in [("Device","device_id"),("Destination","destination_id")] if i[field]==case[field]]}
            for i in items if i["transaction_id"]!=tid and (i["device_id"]==case["device_id"] or i["destination_id"]==case["destination_id"])]
    with db.connect() as c:
        audit=[dict(r) for r in c.execute("SELECT disposition,note,created_at FROM audit WHERE transaction_id=? ORDER BY id DESC",(tid,))]
    return {"case":case,"linked":linked,"audit":audit}
@app.post("/api/cases/{tid}/review")
def review(tid:str,body:Review):
    find_case(tid)
    with db.connect() as c:
        ts=now(); c.execute("UPDATE tx SET disposition=?,note=?,reviewed_at=? WHERE transaction_id=?",(body.disposition,body.note,ts,tid))
        c.execute("INSERT INTO audit(transaction_id,disposition,note,created_at) VALUES(?,?,?,?)",(tid,body.disposition,body.note,ts))
    return {"ok":True}
@app.post("/api/cases/{tid}/ask")
def ask(tid:str,body:Ask):
    case,_=find_case(tid)
    return rag.answer(body.question,case,body.use_llm)
@app.post("/api/import")
def import_csv(body:ImportBody):
    try:
        reader=csv.DictReader(io.StringIO(body.csv_text.lstrip("\ufeff")))
        if reader.fieldnames!=COLS: raise ValueError("CSV header must match sample exactly; use the template")
        results=[]
        for n,row in enumerate(reader,2):
            if n>2001: raise ValueError("Maximum 2,000 rows per import")
            if None in row or None in row.values(): raise ValueError(f"Row {n}: incorrect number of columns")
            try: results.append(Transaction(**row))
            except ValueError as e: raise ValueError(f"Row {n}: invalid value; check required ranges and token IDs") from e
        if not results: raise ValueError("No transactions found")
        if len({r.transaction_id for r in results})!=len(results): raise ValueError("Duplicate transaction IDs in file")
        with db.connect() as c:
            existing_count=c.execute("SELECT COUNT(*) FROM tx WHERE source='import'").fetchone()[0]
            if existing_count+len(results)>10000: raise ValueError("Local workspace limit: 10,000 imported transactions")
            c.executemany("INSERT INTO tx(transaction_id,account_id,device_id,destination_id,amount_usd,account_age_days,attempts_24h,failed_attempts_24h,address_mismatch,created_at,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          [(*(getattr(r,key) for key in COLS),now(),"import") for r in results])
    except (ValueError,csv.Error) as e: raise HTTPException(422,str(e))
    except sqlite3.IntegrityError: raise HTTPException(409,"Transaction ID already exists. Nothing was imported.")
    return {"imported":len(results)}
@app.get("/api/metrics")
def metrics():
    _,report=trained()
    result=dict(report)
    p=ROOT/"data/neural_metrics.json"
    if p.exists():
        try: result["pytorch_challenger"]=json.loads(p.read_text())
        except (ValueError,OSError): pass
    result["retrieval_benchmarks"]=[]
    for mode in ("lexical","hybrid"):
        f=ROOT/"docs"/f"rag_benchmark_{mode}.json"
        if f.exists():
            try: result["retrieval_benchmarks"].append(json.loads(f.read_text()))
            except (ValueError,OSError): pass
    return result
@app.get("/api/config")
def config():
    return {"external_llm_enabled":os.getenv("ENABLE_EXTERNAL_LLM")=="1" and bool(os.getenv("LLM_API_KEY")),"rag_mode":os.getenv("RAG_MODE","lexical")}
@app.get("/api/playbook")
def playbook(): return rag.DOCS
@app.get("/api/template")
def template(): return FileResponse(ROOT/"data/import_example.csv",media_type="text/csv",filename="import_example.csv")
@app.get("/")
def index(): return FileResponse(ROOT/"frontend/index.html")
app.mount("/assets",StaticFiles(directory=ROOT/"frontend"),name="assets")

"""Small hand-authored retrieval benchmark; reports hit@3, MRR@3 and latency.
Measures retrieval only; does not claim factuality or answer quality.
"""
import json,time
from pathlib import Path
from backend.app.rag import retrieve,answer
QUESTIONS=[
 ("What do I inspect for suspicious payment triage?","PB-01"),
 ("A customer had repeated failed authorizations and retries.","PB-02"),
 ("Several accounts share the same device, what does that mean?","PB-03"),
 ("How do I review an address mismatch and tracking?","PB-04"),
 ("What evidence do I gather for a dispute?","PB-05"),
 ("A refund is requested to a different payment account.","PB-06"),
 ("How should I protect card numbers, CVV and personal details?","PB-07"),
 ("What is the limitation of a synthetic model and how do I record decisions?","PB-08"),
]
def run():
    results=[]
    for q,e in QUESTIONS:
        t=time.perf_counter(); docs,mode=retrieve(q)
        ids=[d["id"] for d in docs]; rank=ids.index(e)+1 if e in ids else None
        results.append({"question":q,"expected":e,"retrieved":ids,"rank":rank,"ms":round((time.perf_counter()-t)*1000,2)})
    return {"mode":mode,"cases":len(results),"hit_at_3":sum(r["rank"] is not None for r in results)/len(results),
            "mrr_at_3":sum(1/r["rank"] if r["rank"] else 0 for r in results)/len(results),
            "mean_latency_ms":round(sum(r["ms"] for r in results)/len(results),2),"details":results}
if __name__=="__main__":
    output=run();Path("docs/rag_benchmark.json").write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))

"""Reproducible, synthetic-only risk benchmark. Never a production fraud verdict."""
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURES = ["amount_usd", "account_age_days", "attempts_24h", "failed_attempts_24h",
            "address_mismatch", "shared_device_accounts", "shared_destination_accounts"]
THRESHOLD = 0.35

def make_dataset(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(4.2, 1.15, n), 1, 8000).round(2)
    age = rng.integers(0, 1800, n)
    attempts = np.minimum(rng.poisson(2.5, n) + 1, 50)
    failed = np.minimum(rng.binomial(attempts, 0.18), attempts)
    mismatch = rng.binomial(1, 0.12, n)
    device = rng.choice([1,2,3,4,5,6,7,8], n, p=[.70,.15,.07,.03,.02,.01,.01,.01])
    destination = rng.choice([1,2,3,4,5,6], n, p=[.80,.10,.05,.025,.015,.01])
    logits = (-4.5 + .52*np.log1p(amount/50) + 1.35*(age<35) + .14*attempts
              + .62*failed + 1.2*mismatch + .46*(device-1) + .37*(destination-1)
              + rng.normal(0,.65,n))
    y = rng.binomial(1, 1/(1+np.exp(-logits)))
    return pd.DataFrame(dict(zip(FEATURES, [amount,age,attempts,failed,mismatch,device,destination]))), y

def feature_matrix(df):
    data = df[FEATURES].astype(float).copy()
    data["amount_usd"] = np.log1p(data["amount_usd"])
    data["account_age_days"] = np.log1p(data["account_age_days"])
    return data

def split_data():
    x,y = make_dataset()
    return train_test_split(feature_matrix(x),y,test_size=.25,random_state=42,stratify=y)

def evaluate(y, score, threshold=THRESHOLD):
    pred = np.asarray(score)>=threshold
    return {"roc_auc":round(float(roc_auc_score(y,score)),4),
            "average_precision":round(float(average_precision_score(y,score)),4),
            "precision_at_threshold":round(float(precision_score(y,pred,zero_division=0)),4),
            "recall_at_threshold":round(float(recall_score(y,pred,zero_division=0)),4),
            "f1_at_threshold":round(float(f1_score(y,pred,zero_division=0)),4),
            "brier":round(float(brier_score_loss(y,score)),4),
            "confusion_matrix":confusion_matrix(y,pred).tolist()}

@lru_cache(maxsize=1)
def trained():
    xt,xv,yt,yv = split_data()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(xt,yt)
    score = model.predict_proba(xv)[:,1]
    no_graph=FEATURES[:-2]
    ablation=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)).fit(xt[no_graph],yt)
    ablated_score=ablation.predict_proba(xv[no_graph])[:,1]
    # Interpretable, deliberately simple baseline for comparison.
    base = 1/(1+np.exp(-(-3+.55*xv["failed_attempts_24h"]+1.2*xv["address_mismatch"])))
    return model, {"dataset":"Simulated transactions (not real PayPal data)",
                  "train_rows":len(yt),"test_rows":len(yv),"positive_rate":round(float(np.mean(yv)),4),
                  "threshold":THRESHOLD,"logistic_regression":evaluate(yv,score),
                  "rule_baseline":evaluate(yv,base),
                  "without_graph_features":evaluate(yv,ablated_score),
                  "threshold_sweep":[{"threshold":t,**evaluate(yv,score,t)} for t in (.15,.35,.65)],
                  "limitations":"Random split of synthetic data; results do not establish real-world fraud performance."}

def score_rows(rows):
    if not rows:
        return []
    m,_ = trained()
    x = feature_matrix(pd.DataFrame(rows))
    z = m[0].transform(x)
    contributions = z*m[1].coef_[0]
    scores = m.predict_proba(x)[:,1]
    names = ["Payment amount", "Account age", "Recent attempts", "Failed attempts",
             "Address mismatch", "Linked device accounts", "Linked destination accounts"]
    out = []
    for row,s,con in zip(rows,scores,contributions):
        item = dict(row)
        item["score"] = round(float(s),4)
        item["priority"] = "High" if s >= THRESHOLD else "Medium" if s>=.15 else "Low"
        item["out_of_range"] = [name for name, limit in {"amount_usd":8000,"account_age_days":1800,"attempts_24h":50,"failed_attempts_24h":50,"shared_device_accounts":8,"shared_destination_accounts":6}.items() if row[name] > limit]
        item["drivers"] = [{"feature":names[i],"weight":round(float(con[i]),3)} for i in np.argsort(-con)[:4] if con[i] > 0.05]
        out.append(item)
    return out

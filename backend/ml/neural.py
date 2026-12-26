"""Optional PyTorch MLP challenger; identical held-out split for a fair comparison.
Run: python -m backend.ml.neural
"""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from .risk import split_data, evaluate

def main():
    import torch
    from torch import nn
    torch.manual_seed(42)
    torch.set_num_threads(2)
    xt,xv,yt,yv=split_data()
    scaler=StandardScaler().fit(xt)
    a=torch.tensor(scaler.transform(xt),dtype=torch.float32)
    b=torch.tensor(scaler.transform(xv),dtype=torch.float32)
    y=torch.tensor(yt,dtype=torch.float32).unsqueeze(1)
    net=nn.Sequential(nn.Linear(a.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    loss=nn.BCEWithLogitsLoss()
    net.train()
    for epoch in range(30):
        for ids in torch.randperm(len(a)).split(256):
            opt.zero_grad()
            l=loss(net(a[ids]),y[ids]); l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): score=torch.sigmoid(net(b)).flatten().numpy()
    out={"model":"PyTorch MLP","dataset":"Synthetic, same split as baseline","epochs":30,**evaluate(yv,score)}
    artifact=Path("data/neural_metrics.json"); artifact.parent.mkdir(exist_ok=True)
    artifact.write_text(json.dumps(out,indent=2))
    torch.save({"state_dict":net.state_dict(),"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist()},artifact.with_suffix(".pt"))
    print(json.dumps(out,indent=2))

if __name__=="__main__": main()

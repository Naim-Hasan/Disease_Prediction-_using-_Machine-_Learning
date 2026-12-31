"""
Privacy-Preserving Federated Learning for ECG Arrhythmia Classification
Runnable starter implementation (PyTorch). Place a preprocessed MIT-BIH CSV at
data/mitbih_train.csv and data/mitbih_test.csv. Each row: 187 signal values + label.
Labels should be integer-coded 0..4 (N,S,V,F,Q). The script compares IID and
Dirichlet Non-IID client partitions using FedAvg and centralized training.
"""
import os, copy, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt

SEED=42; CLIENTS=5; ROUNDS=20; LOCAL_EPOCHS=2; BATCH=128; DIRICHLET_ALPHA=.3
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def load_csv(path):
    df=pd.read_csv(path, header=None).dropna()
    x=df.iloc[:,:-1].to_numpy(dtype=np.float32)
    y=df.iloc[:,-1].to_numpy(dtype=np.int64)
    # per-beat z-score; protects against amplitude scale differences
    x=(x-x.mean(axis=1,keepdims=True))/(x.std(axis=1,keepdims=True)+1e-6)
    return x,y

def split_clients(y, n_clients, iid=True, alpha=.3):
    ids=np.arange(len(y)); shards=[[] for _ in range(n_clients)]
    if iid:
        np.random.shuffle(ids)
        return [np.array(s) for s in np.array_split(ids,n_clients)]
    for c in np.unique(y):
        cids=ids[y==c]; np.random.shuffle(cids)
        proportions=np.random.dirichlet(np.repeat(alpha,n_clients))
        cuts=(np.cumsum(proportions)*len(cids)).astype(int)[:-1]
        parts=np.split(cids,cuts)
        for k,p in enumerate(parts): shards[k].extend(p.tolist())
    return [np.asarray(s,dtype=int) for s in shards]

class ECGCNN(nn.Module):
    def __init__(self, classes=5):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv1d(1,32,7,padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Dropout(.15), nn.Conv1d(32,64,5,padding=2), nn.ReLU(),
            nn.MaxPool1d(2), nn.Conv1d(64,64,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(64,64),
                                     nn.ReLU(),nn.Dropout(.2),nn.Linear(64,classes))
    def forward(self,x): return self.classifier(self.features(x))

def train_local(model, x, y, epochs):
    ds=TensorDataset(torch.tensor(x[:,None]),torch.tensor(y))
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True)
    model.train(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loss_fn=nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb,yb in loader:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step()
    return len(ds)

def fedavg(states, counts):
    total=sum(counts); out=copy.deepcopy(states[0])
    for key in out:
        out[key]=sum(states[i][key]*counts[i] for i in range(len(states)))/total
    return out

@torch.no_grad()
def evaluate(model,x,y):
    model.eval(); logits=model(torch.tensor(x[:,None]).to(DEVICE))
    pred=logits.argmax(1).cpu().numpy()
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3,4],average='macro',zero_division=0)
    pw,rw,fw,_=precision_recall_fscore_support(y,pred,average='weighted',zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),precision_macro=p,recall_macro=r,
                f1_macro=f,precision_weighted=pw,recall_weighted=rw,f1_weighted=fw),pred

def run_federated(xtr,ytr,xte,yte,iid=True):
    clients=split_clients(ytr,CLIENTS,iid,DIRICHLET_ALPHA)
    global_model=ECGCNN().to(DEVICE); history=[]
    for rnd in range(ROUNDS):
        states=[]; counts=[]
        for ids in clients:
            local=copy.deepcopy(global_model)
            n=train_local(local,xtr[ids],ytr[ids],LOCAL_EPOCHS)
            states.append({k:v.cpu() for k,v in local.state_dict().items()}); counts.append(n)
        global_model.load_state_dict(fedavg(states,counts))
        metrics,_=evaluate(global_model,xte,yte); metrics['round']=rnd+1
        history.append(metrics); print(('IID' if iid else 'NonIID'),rnd+1,metrics)
    metrics,pred=evaluate(global_model,xte,yte)
    print(classification_report(yte,pred,labels=[0,1,2,3,4],zero_division=0))
    print('Confusion matrix:\\n',confusion_matrix(yte,pred,labels=[0,1,2,3,4]))
    return history,metrics

def run_centralized(xtr,ytr,xte,yte):
    model=ECGCNN().to(DEVICE)
    train_local(model,xtr,ytr,ROUNDS*LOCAL_EPOCHS)
    return evaluate(model,xte,yte)[0]

if __name__=='__main__':
    os.makedirs('results',exist_ok=True)
    xtr,ytr=load_csv('data/mitbih_train.csv'); xte,yte=load_csv('data/mitbih_test.csv')
    # Keep test data untouched; client-local validation can be added from each train shard.
    hi,mi=run_federated(xtr,ytr,xte,yte,True)
    hn,mn=run_federated(xtr,ytr,xte,yte,False)
    mc=run_centralized(xtr,ytr,xte,yte)
    pd.DataFrame(hi).to_csv('results/iid_round_metrics.csv',index=False)
    pd.DataFrame(hn).to_csv('results/noniid_round_metrics.csv',index=False)
    summary=pd.DataFrame([{'model':'FedAvg IID',**mi},{'model':'FedAvg Non-IID',**mn},{'model':'Centralized',**mc}])
    summary.to_csv('results/final_comparison.csv',index=False); print(summary)
    plt.figure(figsize=(7,4))
    plt.plot([m['round'] for m in hi],[m['f1_macro'] for m in hi],label='FedAvg IID')
    plt.plot([m['round'] for m in hn],[m['f1_macro'] for m in hn],label='FedAvg Non-IID')
    plt.xlabel('Communication round'); plt.ylabel('Test Macro-F1'); plt.grid(True); plt.legend()
    plt.tight_layout(); plt.savefig('results/f1_vs_round.png',dpi=180)

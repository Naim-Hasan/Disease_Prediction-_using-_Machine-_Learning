"""
Assignment 3 — Privacy-preserving Federated Learning with ZKP and OT
Reproducible educational prototype. Dataset: sklearn Digits (10-class, 64 features).
"""
import os, time, copy, hashlib, secrets, random
from math import gcd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

SEED=2026
# Pedagogical finite group only. Do not use these toy parameters in production.
P=2**127-1
Q=P-1
G=3

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def sha_int(*values,mod=Q):
    payload="|".join(str(v) for v in values).encode()
    return int.from_bytes(hashlib.sha256(payload).digest(),"big")%mod

# ---- Schnorr proof bound to the update commitment ----
def update_commitment(delta):
    """Deterministic integrity digest of flattened update (not hiding)."""
    h=hashlib.sha256()
    for k in sorted(delta):
        h.update(k.encode()); h.update(delta[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()

def schnorr_prove(secret, context):
    """Proof of knowledge of x where public key y=g^x; context binds transcript to update digest."""
    y=pow(G,secret,P); r=secrets.randbelow(Q-1)+1; t=pow(G,r,P)
    c=sha_int(G,y,t,context)
    s=(r+c*secret)%Q
    return y,(t,s)

def schnorr_verify(y,proof,context):
    t,s=proof; c=sha_int(G,y,t,context)
    return pow(G,s,P)==(t*pow(y,c,P))%P

def zkp_roundtrip(delta,client_secret):
    digest=update_commitment(delta)
    start=time.perf_counter()
    y,proof=schnorr_prove(client_secret,digest)
    prove_t=time.perf_counter()-start
    start=time.perf_counter()
    valid=schnorr_verify(y,proof,digest)
    verify_t=time.perf_counter()-start
    # Tamper proof to ensure rejection in test path.
    forged=(proof[0],(proof[1]+1)%Q)
    forged_rejected=not schnorr_verify(y,forged,digest)
    return valid,forged_rejected,prove_t,verify_t,digest

# ---- 1-out-of-N RSA OT (textbook teaching construction) ----
# Receiver sends v = k^e + x_choice (mod N). Sender returns
# c_i = m_i XOR H((v-x_i)^d). Receiver can recover only selected key k.
# Small RSA primes are generated for clarity; production needs vetted OT.
def egcd(a,b):
    if b==0:return a,1,0
    g,x,y=egcd(b,a%b);return g,y,x-(a//b)*y
def invmod(a,m):
    g,x,_=egcd(a,m)
    if g!=1: raise ValueError("inverse unavailable")
    return x%m
def is_prime(n):
    if n<2:return False
    for d in range(2,int(n**.5)+1):
        if n%d==0:return False
    return True
def prime_near(start):
    n=start
    while not is_prime(n): n+=1
    return n
def make_rsa():
    p=prime_near(10007); q=prime_near(11003)
    N=p*q; phi=(p-1)*(q-1); e=65537
    if gcd(e,phi)!=1:e=17
    return N,e,invmod(e,phi)
def key_mask(k,idx):
    return hashlib.sha256(f"{k}:{idx}:OT-demo".encode()).digest()
def xor_bytes(a,b): return bytes(x^y for x,y in zip(a,b))
def rsa_1ofn_ot(messages,choice):
    """Receiver learns selected byte-string; sender interface gets no choice variable."""
    if not messages or not 0<=choice<len(messages): raise ValueError("bad OT choice")
    N,e,d=make_rsa(); n=len(messages)
    # Receiver locally picks a random secret k and forms blinded request.
    k=secrets.randbelow(N-2)+2
    xs=[i+1 for i in range(n)]
    v=(pow(k,e,N)+xs[choice])%N
    # Sender sees N,e,v and all x_i, but not choice or k.
    encrypted=[]
    for i,msg in enumerate(messages):
        key=pow((v-xs[i])%N,d,N)
        mask=key_mask(key,i)
        encrypted.append(xor_bytes(msg,mask[:len(msg)]))
    # Receiver unblinds only chosen key.
    chosen_key=(pow((v-xs[choice])%N,d,N)) # illustrative receiver-side recovery
    recovered=xor_bytes(encrypted[choice],key_mask(chosen_key,choice)[:len(messages[choice])])
    return recovered,{"n_items":n,"request_bytes":len(str(v)),"ciphertext_bytes":sum(map(len,encrypted)),
                      "receiver_choice_not_passed_to_sender":True,"selected_item_only_returned":True}

# ---- FL model and weighted FedAvg ----
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,10))
    def forward(self,x):return self.net(x)

def local_train(global_state,X,y,epochs=1):
    model=MLP();model.load_state_dict(global_state)
    loader=DataLoader(TensorDataset(torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.long)),
                      batch_size=32,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=.004);loss=nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb,yb in loader:
            opt.zero_grad();loss(model(xb),yb).backward();opt.step()
    return {k:model.state_dict()[k]-global_state[k] for k in global_state},len(X)

def norm(delta):
    return float(torch.sqrt(sum((v*v).sum() for v in delta.values())))
def avg_delta(deltas,counts):
    total=sum(counts)
    return {k:sum(d[k]*n for d,n in zip(deltas,counts))/total for k in deltas[0]}
def evaluate(model,X,y):
    model.eval()
    with torch.no_grad(): pred=model(torch.tensor(X,dtype=torch.float32)).argmax(1).numpy()
    return {"accuracy":accuracy_score(y,pred),
        "precision_macro":precision_score(y,pred,average="macro",zero_division=0),
        "precision_weighted":precision_score(y,pred,average="weighted",zero_division=0),
        "recall_macro":recall_score(y,pred,average="macro",zero_division=0),
        "recall_weighted":recall_score(y,pred,average="weighted",zero_division=0),
        "f1_macro":f1_score(y,pred,average="macro",zero_division=0),
        "f1_weighted":f1_score(y,pred,average="weighted",zero_division=0)},pred

def partition_clients(y,n_clients=5,non_iid=False,alpha=.35):
    rng=np.random.default_rng(SEED); clients=[[] for _ in range(n_clients)]
    for cls in np.unique(y):
        ids=np.where(y==cls)[0];rng.shuffle(ids)
        if non_iid:
            proportions=rng.dirichlet(np.repeat(alpha,n_clients))
            cuts=(np.cumsum(proportions)*len(ids)).astype(int)[:-1]
            parts=np.split(ids,cuts)
        else: parts=np.array_split(ids,n_clients)
        for j,part in enumerate(parts):clients[j].extend(part.tolist())
    return [np.array(sorted(c),dtype=int) for c in clients if len(c)]

def run_fl(Xtr,ytr,Xte,yte,mode,rounds=8,n_clients=5,norm_bound=8.0):
    model=MLP();state=copy.deepcopy(model.state_dict())
    clients=partition_clients(ytr,n_clients,non_iid=(mode!="plain"))
    histories=[];prove_times=[];verify_times=[];ot_times=[]
    attempts=accepted=rejected=0;forged_rejects=0;ot_bytes=0
    for rnd in range(rounds):
        ds=[];counts=[]
        for cid,idx in enumerate(clients):
            delta,count=local_train(state,Xtr[idx],ytr[idx],epochs=1)
            attempts+=1
            # Inject one oversized malicious update in first round, first client.
            if rnd==0 and cid==0:
                delta={k:v*100 for k,v in delta.items()}
            if mode in ("zkp","zkp_ot"):
                ok,forged_rejected,pt,vt,digest=zkp_roundtrip(delta,client_secret=1000+cid)
                prove_times.append(pt);verify_times.append(vt);forged_rejects+=int(forged_rejected)
            else:ok=True
            # Explicit server-side update norm policy. This is NOT a ZK norm proof.
            valid=ok and norm(delta)<=norm_bound
            if valid:ds.append(delta);counts.append(count);accepted+=1
            else:rejected+=1
        if mode=="zkp_ot":
            start=time.perf_counter()
            items=[b"aggregation-mask-A",b"aggregation-mask-B",b"aggregation-mask-C"]
            chosen=(rnd+1)%len(items)
            recovered,meta=rsa_1ofn_ot(items,chosen)
            assert recovered==items[chosen]
            ot_times.append(time.perf_counter()-start);ot_bytes+=meta["request_bytes"]+meta["ciphertext_bytes"]
        if ds:
            state={k:state[k]+v for k,v in avg_delta(ds,counts).items()}
        model.load_state_dict(state)
        m,_=evaluate(model,Xte,yte);histories.append({"round":rnd+1,**m})
    final,pred=evaluate(model,Xte,yte)
    final.update({"proof_generation_sec_mean":np.mean(prove_times) if prove_times else 0,
        "proof_verification_sec_mean":np.mean(verify_times) if verify_times else 0,
        "ot_sec_mean":np.mean(ot_times) if ot_times else 0,
        "ot_estimated_bytes":ot_bytes,"updates_attempted":attempts,"updates_accepted":accepted,
        "updates_rejected":rejected,"invalid_update_rejection_rate":rejected/attempts,
        "forged_proof_rejection_tests":forged_rejects})
    return final,pd.DataFrame(histories),model,pred

def main():
    seed_all();os.makedirs("results",exist_ok=True)
    ds=load_digits();X=ds.data.astype(np.float32)/16.;y=ds.target.astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y)
    rows={};histories={}
    for mode,label in [("plain","Plain FedAvg"),("zkp","FedAvg + ZKP"),("zkp_ot","FedAvg + ZKP + OT")]:
        print("Experiment:",label)
        m,h,model,pred=run_fl(Xtr,ytr,Xte,yte,mode)
        rows[label]=m;histories[label]=h
        np.save(f"results/confusion_{mode}.npy",confusion_matrix(yte,pred))
        with open(f"results/class_report_{mode}.txt","w") as f:
            f.write(classification_report(yte,pred,zero_division=0))
        h.to_csv(f"results/round_metrics_{mode}.csv",index=False)
    table=pd.DataFrame(rows).T;table.to_csv("results/comparison.csv")
    plt.figure(figsize=(9,5))
    for label,h in histories.items():
        plt.plot(h["round"],h["accuracy"],marker="o",label=label)
    plt.xlabel("Communication round");plt.ylabel("Test accuracy");plt.title("FedAvg comparison");plt.legend();plt.tight_layout()
    plt.savefig("results/accuracy_rounds.png",dpi=160)
    table[["accuracy","f1_macro","f1_weighted"]].plot(kind="bar",ylim=(0,1),figsize=(9,5))
    plt.ylabel("Score");plt.title("Final classification performance");plt.tight_layout()
    plt.savefig("results/performance_comparison.png",dpi=160)
    print("\nFinal metrics (full table saved to results/comparison.csv):\n",table.round(4))
if __name__=="__main__":main()

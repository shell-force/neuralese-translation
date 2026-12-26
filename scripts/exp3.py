# Etapa 3: análisis por síntesis con candidatos = (mapa lineal) U (predicción del propio modelo de lenguaje) y caché de contexto.
import json, time, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(3); np.random.seed(3)
M="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M); mod=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float32); mod.eval()
T0=time.time(); log=lambda *a: print(f"[{time.time()-T0:6.0f}s]",*a,flush=True)
msgs=json.load(open("/out/mensajes_etapa2.json")); NTR=50; test=msgs[NTR:]
E=mod.get_input_embeddings().weight.detach().numpy(); En=E/np.linalg.norm(E,axis=1,keepdims=True)
def state(m,L):
    with torch.no_grad(): return mod(torch.tensor([m]),output_hidden_states=True).hidden_states[L][0].numpy()
res={}
for L in (24,12):
    X=np.concatenate([state(m,L) for m in msgs[:NTR]]); Y=np.concatenate([E[m] for m in msgs[:NTR]])
    W=np.linalg.solve(X.T@X+1e-3*np.trace(X.T@X)/X.shape[1]*np.eye(X.shape[1]),X.T@Y)
    Q,_=np.linalg.qr(np.random.RandomState(11).randn(X.shape[1],X.shape[1]))
    A=np.concatenate([state(m,L) for m in msgs[:20]]); B=A@Q
    U,_,Vt=np.linalg.svd(B.T@A); Qhat=U@Vt
    res[L]={}
    for nombre,canal in (("sin_clave",lambda s:s),("con_rotacion_secreta",lambda s:(s@Q)@Qhat.T)):
        full=tokok=tot=0; ejemplos=[]
        for m in test:
            recv=canal(state(m,L)); dec=[]
            for t in range(len(m)):
                p=recv[t]@W; p=p/np.linalg.norm(p); lin=np.argsort(-(En@p))[:48].tolist()
                if t==0:
                    cand=lin[:96]; 
                    with torch.no_grad(): h=mod(torch.tensor([[c] for c in cand]),output_hidden_states=True).hidden_states[L][:,0,:].numpy()
                else:
                    with torch.no_grad():
                        o=mod(torch.tensor([dec]),use_cache=True); lm=torch.topk(o.logits[0,-1],48).indices.tolist()
                        cand=list(dict.fromkeys(lin+lm)); pkv=o.past_key_values; pkv.batch_repeat_interleave(len(cand))
                        h=mod(input_ids=torch.tensor(cand)[:,None],past_key_values=pkv,output_hidden_states=True).hidden_states[L][:,0,:].numpy()
                d=np.linalg.norm(h-recv[t][None,:],axis=1); dec.append(cand[int(d.argmin())])
            tokok+=sum(int(a==b) for a,b in zip(dec,m)); tot+=len(m); full+=int(dec==m)
            if len(ejemplos)<2: ejemplos.append(dict(original=tok.decode(m),traducido=tok.decode(dec),igual=dec==m))
        res[L][nombre]=dict(tokens_ok=tokok/tot,mensajes_100=full/len(test),ejemplos=ejemplos)
        log("capa",L,nombre,{k:v for k,v in res[L][nombre].items() if k!="ejemplos"})
        json.dump(dict(etapa=3,modelo=M,n_test=len(test),resultados=res),open("/out/etapa3.json","w"),indent=1,ensure_ascii=False)
log("FIN etapa 3")

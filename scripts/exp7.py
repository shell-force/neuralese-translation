# Etapa 7 (busqueda en haz, beam=3, con diagnostico del primer error): igual que la 3, pero con comprobación de exactitud: si ningún candidato reproduce el vector (distancia ~0), se amplía la búsqueda.
import json, time, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(3); np.random.seed(3)
M="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M); mod=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float32); mod.eval()
T0=time.time(); log=lambda *a: print(f"[{time.time()-T0:6.0f}s]",*a,flush=True)
msgs=json.load(open("/out/mensajes_etapa2.json")); NTR=50; test=msgs[NTR:]; L=int(__import__("os").environ["CAPA"])
E=mod.get_input_embeddings().weight.detach().numpy(); En=E/np.linalg.norm(E,axis=1,keepdims=True)
def state(m):
    with torch.no_grad(): return mod(torch.tensor([m]),output_hidden_states=True).hidden_states[L][0].numpy()
X=np.concatenate([state(m) for m in msgs[:NTR]]); Y=np.concatenate([E[m] for m in msgs[:NTR]])
W=np.linalg.solve(X.T@X+1e-3*np.trace(X.T@X)/X.shape[1]*np.eye(X.shape[1]),X.T@Y)
Q,_=np.linalg.qr(np.random.RandomState(11).randn(X.shape[1],X.shape[1]))
A=np.concatenate([state(m) for m in msgs[:NTR]]); U,_,Vt=np.linalg.svd((A@Q).T@A); Qhat=U@Vt
def score(dec,cands,recv,use_cache):
    out=[]
    for i in range(0,len(cands),200):
        c=cands[i:i+200]
        with torch.no_grad():
            if not dec: h=mod(torch.tensor([[x] for x in c]),output_hidden_states=True).hidden_states[L][:,0,:].numpy()
            else:
                o=mod(torch.tensor([dec]),use_cache=True); pkv=o.past_key_values; pkv.batch_repeat_interleave(len(c))
                h=mod(input_ids=torch.tensor(c)[:,None],past_key_values=pkv,output_hidden_states=True).hidden_states[L][:,0,:].numpy()
        out.append(np.linalg.norm(h-recv[None,:],axis=1))
    return np.concatenate(out)
B=3
def cands_for(dec,recv_t,p_order):
    cand=p_order[:48].tolist()
    if dec:
        with torch.no_grad(): cand=list(dict.fromkeys(cand+torch.topk(mod(torch.tensor([dec])).logits[0,-1],48).indices.tolist()))
    return cand
res={}; diag=[]
nombre="con_rotacion_secreta_haz3"
full=tokok=tot=amp=0; ej=[]
for mi,m in enumerate(test):
    recv=(state(m)@Q)@Qhat; beams=[([],0.0)]
    for t in range(len(m)):
        p=recv[t]@W; p=p/np.linalg.norm(p); order=np.argsort(-(En@p)); nr=np.linalg.norm(recv[t]); new=[]
        for dec,c in beams:
            cand=cands_for(dec,recv[t],order); d=score(dec,cand,recv[t],True)
            if d.min()>0.02*nr:
                amp+=1; cand=order[:3000].tolist(); d=score(dec,cand,recv[t],True)
            for j in np.argsort(d)[:B]: new.append((dec+[cand[int(j)]],c+float(d[j])/nr))
        new.sort(key=lambda x:x[1]); beams=new[:B]
    dec=beams[0][0]
    tokok+=sum(int(a==b) for a,b in zip(dec,m)); tot+=len(m); full+=int(dec==m)
    if dec!=m:
        k=next(i for i,(a,b) in enumerate(zip(dec,m)) if a!=b) if len(dec)==len(m) else 0
        diag.append(dict(msg=mi,pos=k,real=tok.decode([m[k]]),elegido=tok.decode([dec[k]]),costo_elegido=beams[0][1],en_haz=any(b[0]==m for b in beams)))
    if len(ej)<3: ej.append(dict(original=tok.decode(m),traducido=tok.decode(dec),igual=dec==m))
    log("msg",mi,dec==m)
res[nombre]=dict(tokens_ok=tokok/tot,mensajes_100=full/len(test),busquedas_ampliadas=amp,ejemplos=ej,errores=diag)
log(nombre,{k:v for k,v in res[nombre].items() if k not in("ejemplos","errores")},diag)
json.dump(dict(etapa=7,modelo=M,capa=L,n_test=len(test),resultados=res),open("/out/etapa7_capa"+str(L)+".json","w"),indent=1,ensure_ascii=False)
log("FIN etapa 7")

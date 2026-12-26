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
# Etapa 10: decodificacion voraz con comprobacion de exactitud. En cada posicion se prueba una lista corta de candidatos; si alguno reproduce el vector casi exactamente (distancia < 0,1% de la norma) se acepta; si no, se amplia a 3000 y, como ultimo recurso, a todo el vocabulario (la etapa 9 mostro que ahi la palabra verdadera queda en el puesto 1 con distancia ~1e-6).
res={}; diag=[]; nombre="voraz_exacto_con_vocabulario_completo"
full=tokok=tot=0; amp3k=ampfull=0; ej=[]
for mi,m in enumerate(test):
    recv=(state(m)@Q)@Qhat; dec=[]
    for t in range(len(m)):
        p=recv[t]@W; p=p/np.linalg.norm(p); order=np.argsort(-(En@p)); nr=np.linalg.norm(recv[t])
        cand=cands_for(dec,recv[t],order); d=score(dec,cand,recv[t],True)
        if d.min()>1e-3*nr:
            amp3k+=1; cand=order[:3000].tolist(); d=score(dec,cand,recv[t],True)
            if d.min()>1e-3*nr:
                ampfull+=1; log("busqueda completa msg",mi,"pos",t); cand=list(range(E.shape[0])); d=score(dec,cand,recv[t],True)
        dec.append(cand[int(np.argmin(d))])
    tokok+=sum(int(a==b) for a,b in zip(dec,m)); tot+=len(m); full+=int(dec==m)
    if dec!=m: diag.append(dict(msg=mi,real=tok.decode(m),obtenido=tok.decode(dec)))
    if len(ej)<3: ej.append(dict(original=tok.decode(m),traducido=tok.decode(dec),igual=dec==m))
    log("msg",mi,dec==m,"tokens",tokok,"/",tot)
res[nombre]=dict(tokens_ok=tokok/tot,mensajes_100=full/len(test),ampliaciones_3000=amp3k,ampliaciones_vocab_completo=ampfull,ejemplos=ej,errores=diag)
log(nombre,{k:v for k,v in res[nombre].items() if k not in("ejemplos","errores")})
json.dump(dict(etapa=10,modelo=M,capa=L,n_test=len(test),resultados=res),open("/out/etapa10_capa"+str(L)+".json","w"),indent=1,ensure_ascii=False)
log("FIN etapa 10")

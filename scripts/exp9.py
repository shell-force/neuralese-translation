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
# Etapa 9 (diagnostico): en los 2 mensajes que fallan, con el prefijo correcto, se mide la distancia de TODO el vocabulario y se mira donde queda el token verdadero.
out=[]
for mi,pos in [(1,1),(9,8)]:
    m=test[mi]; recv=(state(m)@Q)@Qhat; t=pos; dec=m[:t]
    nr=float(np.linalg.norm(recv[t])); cand=list(range(E.shape[0]))
    d=score(dec,cand,recv[t],True); order=np.argsort(d); real=m[t]
    log("dbg",len(d),len(order),real,type(real),int(order.max()),int(np.isnan(d).sum()),E.shape)
    rank=int(np.where(order==real)[0][0]) if (order==real).any() else -1
    # distancia ideal: estado real sin rotacion estimada
    ideal=float(np.linalg.norm(state(m)[t]-recv[t]))
    r=dict(msg=mi,pos=pos,real=tok.decode([real]),rank_real=rank,dist_real=float(d[real])/nr,dist_min=float(d[order[0]])/nr,mejor=tok.decode([int(order[0])]),top5=[tok.decode([int(x)]) for x in order[:5]],error_rotacion_relativo=ideal/nr)
    log(r); out.append(r)
json.dump(out,open("/out/etapa9_diagnostico.json","w"),indent=1,ensure_ascii=False); log("FIN etapa 9")

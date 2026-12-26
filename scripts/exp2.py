# Etapa 2: traducción por "análisis por síntesis": el traductor usa su propio modelo para comprobar,
# token a token, qué palabra produce EXACTAMENTE el vector recibido. Se mide igualdad con el texto original.
import json, time, torch, numpy as np, random
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(3); random.seed(2); torch.manual_seed(2); np.random.seed(2)
M="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M); mod=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float32); mod.eval()
T0=time.time(); log=lambda *a: print(f"[{time.time()-T0:6.0f}s]",*a,flush=True)
topics=["un pedido de una tienda online","una cita en una clínica","un error en una factura","una app de fidelización","copias de seguridad","una duda sobre el envío","un cliente que quiere una web","soporte técnico del móvil","una reserva de restaurante","un presupuesto de software"]
NTR,NTE=50,12
msgs=[]
for i in range(NTR+NTE):
    p=f"Escribe un mensaje corto de un agente de IA a otro agente sobre {random.choice(topics)}. Máximo 40 palabras."
    ids=tok(tok.apply_chat_template([{"role":"user","content":p}],add_generation_prompt=True,tokenize=False),return_tensors="pt").input_ids
    with torch.no_grad(): o=mod.generate(ids,max_new_tokens=40,do_sample=True,temperature=0.9,top_p=0.95)
    msgs.append(o[0,ids.shape[1]:].tolist())
json.dump(msgs,open("/out/mensajes_etapa2.json","w")); log("mensajes listos")
E=mod.get_input_embeddings().weight.detach().numpy(); En=E/np.linalg.norm(E,axis=1,keepdims=True)
def H(seqs,L):
    x=torch.tensor(seqs)
    with torch.no_grad(): h=mod(x,output_hidden_states=True).hidden_states[L]
    return h
def state(m,L): return H([m],L)[0].numpy()
res={}
for L in (8,16,24):
    X=np.concatenate([state(m,L) for m in msgs[:NTR]]); Y=np.concatenate([E[m] for m in msgs[:NTR]])
    W=np.linalg.solve(X.T@X+1e-3*np.trace(X.T@X)/X.shape[1]*np.eye(X.shape[1]),X.T@Y)
    # clave secreta: rotación ortogonal desconocida para el traductor; la estima con 20 pares texto-vector conocidos (Procrustes)
    Q,_=np.linalg.qr(np.random.RandomState(11).randn(X.shape[1],X.shape[1]))
    A=np.concatenate([state(m,L) for m in msgs[:20]]); B=A@Q
    U,_,Vt=np.linalg.svd(B.T@A); Qhat=(U@Vt)   # B ≈ A Q  ->  A ≈ B Qhat^T ; Qhat estimada
    out={}
    for nombre,canal in (("sin_clave",lambda s:s),("con_rotacion_secreta",lambda s:(s@Q)@ (U@Vt).T)):
        full=tokok=tot=0
        for m in msgs[NTR:]:
            recv=canal(state(m,L)); dec=[]
            for t in range(len(m)):
                p=recv[t]@W; p=p/np.linalg.norm(p); cand=np.argsort(-(En@p))[:16].tolist()
                seqs=[dec+[c] for c in cand]
                h=H(seqs,L)[:,t,:].numpy()
                d=np.linalg.norm(h-recv[t][None,:],axis=1); dec.append(cand[int(d.argmin())])
            ok=sum(int(a==b) for a,b in zip(dec,m)); tokok+=ok; tot+=len(m); full+=int(dec==m)
            if nombre=="sin_clave" and L==24 and full<=2: log("ORIGINAL:",tok.decode(m)); log("TRADUCIDO:",tok.decode(dec))
        out[nombre]=dict(tokens_ok=tokok/tot,mensajes_100=full/len(msgs[NTR:]))
        log("capa",L,nombre,out[nombre])
    res[L]=out
json.dump(dict(etapa=2,modelo=M,n_train=NTR,n_test=NTE,resultados=res),open("/out/etapa2.json","w"),indent=1); log("FIN etapa 2")

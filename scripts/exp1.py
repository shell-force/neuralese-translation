# Etapa 1: ¿se pueden traducir a texto los vectores que un agente A envía a un agente B?
# Agente A y B = mismo modelo abierto (Qwen2.5-0.5B-Instruct). Canal "neuralese" = estados ocultos por token.
import json, time, torch, numpy as np, random
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(3); random.seed(1); torch.manual_seed(1)
M="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M); mod=AutoModelForCausalLM.from_pretrained(M,torch_dtype=torch.float32); mod.eval()
T0=time.time(); log=lambda *a: print(f"[{time.time()-T0:6.0f}s]",*a,flush=True)
topics=["un pedido de una tienda online","una cita en una clínica","un error en una factura","una app de fidelización","copias de seguridad","una duda sobre el envío","un cliente que quiere una web","soporte técnico del móvil","una reserva de restaurante","un presupuesto de software"]
msgs=[]
for i in range(160):
    p=f"Escribe un mensaje corto de un agente de IA a otro agente sobre {random.choice(topics)}. Máximo 40 palabras."
    ids=tok(tok.apply_chat_template([{"role":"user","content":p}],add_generation_prompt=True,tokenize=False),return_tensors="pt").input_ids
    with torch.no_grad(): o=mod.generate(ids,max_new_tokens=48,do_sample=True,temperature=0.9,top_p=0.95)
    msgs.append(o[0,ids.shape[1]:].tolist())
    if i%20==0: log("mensajes",i)
LAY=[4,8,12,16,20,24]
def states(m):
    x=torch.tensor([m]);
    with torch.no_grad(): h=mod(x,output_hidden_states=True).hidden_states
    return {L:h[L][0].numpy() for L in LAY}, x[0].numpy()
data=[states(m) for m in msgs]
tr,te=data[:120],data[120:]
E=mod.get_input_embeddings().weight.detach().numpy(); En=E/np.linalg.norm(E,axis=1,keepdims=True)
res={}
def evalmap(W,Xs,toks):
    pred=(Xs@W); pred/= (np.linalg.norm(pred,axis=1,keepdims=True)+1e-9); return (pred@En.T).argmax(1)
for L in LAY:
    X=np.concatenate([d[0][L] for d in tr]); Y=np.concatenate([E[d[1]] for d in tr])
    W=np.linalg.lstsq(X.T@X+1e-2*np.eye(X.shape[1])*np.trace(X.T@X)/X.shape[1]*1e-4,X.T@Y,rcond=None)[0]
    ok=tot=full=0
    for s,t in te:
        p=evalmap(W,s[L],t); a=(p==t); ok+=a.sum(); tot+=len(t); full+=bool(a.all())
    # clave secreta: rotación ortogonal aleatoria aplicada a los vectores que viajan por el canal
    Q,_=np.linalg.qr(np.random.RandomState(7).randn(X.shape[1],X.shape[1]))
    ok2=tot2=full2=0
    # el traductor solo conoce 20 mensajes con su texto (pares conocidos) y alinea con mínimos cuadrados
    Xr=np.concatenate([d[0][L]@Q for d in tr[:20]]); Yr=np.concatenate([E[d[1]] for d in tr[:20]])
    W2=np.linalg.lstsq(Xr.T@Xr+1e-3*np.trace(Xr.T@Xr)/Xr.shape[1]*np.eye(Xr.shape[1]),Xr.T@Yr,rcond=None)[0]
    for s,t in te:
        p=evalmap(W2,s[L]@Q,t); a=(p==t); ok2+=a.sum(); tot2+=len(t); full2+=bool(a.all())
    res[L]=dict(tokens_ok=float(ok/tot),mensajes_100=float(full/len(te)),rotado_tokens_ok=float(ok2/tot2),rotado_mensajes_100=float(full2/len(te)))
    log("capa",L,res[L])
json.dump(dict(etapa=1,modelo=M,n_train=len(tr),n_test=len(te),resultados=res),open("/out/etapa1.json","w"),indent=1)
log("FIN etapa 1")

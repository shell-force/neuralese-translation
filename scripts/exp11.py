# Etapa 11: VALIDACIÓN AMPLIA del traductor de la etapa 10 (decodificación voraz con comprobación de exactitud).
# Experimentos (cada uno guarda su avance; si se interrumpe, se reanuda):
#   A  200 mensajes NUEVOS generados por el modelo, capa 12, clave 11
#   B  50 mensajes, capa 12, OTRA clave (23)
#   C  100 textos externos (anuncios reales de Shell Force en es/en/pt, NO generados por el modelo), capa 12, clave 11
#   D  otras capas (6, 18, 22) con 40 mensajes
#   E  control SIN clave correcta (rotación equivocada), solo lista corta: debe fallar
# Reglas: se entrena con mensajes[:50] (igual que antes) y se prueba SIEMPRE con mensajes que el traductor nunca vio.
import json, os, sys, time, copy, random, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(3)
M = os.environ.get("MODELO", "Qwen/Qwen2.5-0.5B-Instruct")
OUT = "/out/etapa11"; os.makedirs(OUT, exist_ok=True)
SOLO = os.environ.get("SOLO", "")          # p.ej. "A" o "A,B"
PRUEBA = os.environ.get("PRUEBA", "") == "1"   # modo prueba rápida
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(M)
full = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32); full.eval()
E = full.get_input_embeddings().weight.detach().numpy(); En = E / np.linalg.norm(E, axis=1, keepdims=True)
NV = E.shape[0]

def trunc(L):
    m = copy.deepcopy(full); m.model.layers = m.model.layers[:L]; m.config.num_hidden_layers = L
    m.model.norm = torch.nn.Identity(); m.eval(); return m

# ---------- corpus ----------
base = json.load(open("/out/mensajes_etapa2.json"))      # 62: 50 entrenamiento + 12 prueba (etapa 2)
CORP = "/out/corpus_generado.json"
if not os.path.exists(CORP):
    ns = {}; src = open("/w/exp2.py").read()
    exec(re.search(r"^topics=.*$", src, re.M).group(0), ns); topics = ns["topics"]
    random.seed(1234); torch.manual_seed(1234); new = []
    for i in range(200):
        p = f"Escribe un mensaje corto de un agente de IA a otro agente sobre {random.choice(topics)}. Máximo 40 palabras."
        ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False), return_tensors="pt").input_ids
        with torch.no_grad(): o = full.generate(ids, max_new_tokens=40, do_sample=True, temperature=0.9, top_p=0.95)
        new.append(o[0, ids.shape[1]:].tolist())
    json.dump(base[:50] + new, open(CORP, "w")); log("corpus generado listo")
gen = json.load(open(CORP)); train = gen[:50]; nuevos = gen[50:]
ext = [tok(t).input_ids[:80] for t in json.load(open("/out/anuncios.json"))]
ext = [t for t in ext if len(t) >= 25][:100]

# ---------- decodificador ----------
def montar(L, keyseed, wrong=False):
    mod = trunc(L)
    def state(m):
        with torch.no_grad(): return mod.model(torch.tensor([m]), output_hidden_states=True).hidden_states[L][0].numpy()
    X = np.concatenate([state(m) for m in train]); Y = np.concatenate([E[m] for m in train])
    W = np.linalg.solve(X.T @ X + 1e-3 * np.trace(X.T @ X) / X.shape[1] * np.eye(X.shape[1]), X.T @ Y)
    Q, _ = np.linalg.qr(np.random.RandomState(keyseed).randn(X.shape[1], X.shape[1]))
    A = np.concatenate([state(m) for m in train]); U, _, Vt = np.linalg.svd((A @ Q).T @ A); Qhat = U @ Vt
    if wrong: Qhat = np.eye(X.shape[1])          # el traductor NO conoce la clave
    return mod, state, W, Q, Qhat

def score(mod, L, dec, c, recv):
    out = []
    for i in range(0, len(c), 200):
        cc = c[i:i + 200]
        with torch.no_grad():
            if not dec: h = mod.model(torch.tensor([[x] for x in cc]), output_hidden_states=True).hidden_states[L][:, 0, :].numpy()
            else:
                o = mod.model(torch.tensor([dec]), use_cache=True); pkv = o.past_key_values; pkv.batch_repeat_interleave(len(cc))
                h = mod.model(input_ids=torch.tensor(cc)[:, None], past_key_values=pkv, output_hidden_states=True).hidden_states[L][:, 0, :].numpy()
        out.append(np.linalg.norm(h - recv[None, :], axis=1))
    return np.concatenate(out)

def corto(dec, order):
    cand = order[:48].tolist()
    if dec:
        with torch.no_grad(): cand = list(dict.fromkeys(cand + torch.topk(full(torch.tensor([dec])).logits[0, -1], 48).indices.tolist()))
    return cand

def decodificar(mod, state, W, Q, Qhat, L, m, fallback=True):
    recv = (state(m) @ Q) @ Qhat; dec = []; tiers = {"corto": 0, "3000": 0, "20000": 0, "completo": 0}
    for t in range(len(m)):
        p = recv[t] @ W; p = p / np.linalg.norm(p); order = np.argsort(-(En @ p)); nr = np.linalg.norm(recv[t])
        cand = corto(dec, order); d = score(mod, L, dec, cand, recv[t]); tier = "corto"
        if fallback:
            for nombre, n in (("3000", 3000), ("20000", 20000), ("completo", NV)):
                if d.min() <= 1e-3 * nr: break
                cand = order[:n].tolist() if n < NV else list(range(NV)); tier = nombre
                if nombre == "completo": log("   búsqueda completa, pos", t)
                d = score(mod, L, dec, cand, recv[t])
        tiers[tier] += 1; dec.append(cand[int(np.argmin(d))])
    return dec, tiers

def experimento(nombre, textos, L, key, fallback=True, wrong=False):
    f = f"{OUT}/{nombre}.json"
    est = json.load(open(f)) if os.path.exists(f) else dict(nombre=nombre, capa=L, clave=key, modelo=M, fallback=fallback, clave_equivocada=wrong, hechos=[])
    mod, state, W, Q, Qhat = montar(L, key, wrong)
    for i in range(len(est["hechos"]), len(textos)):
        m = textos[i]; t0 = time.time(); dec, tiers = decodificar(mod, state, W, Q, Qhat, L, m, fallback)
        est["hechos"].append(dict(i=i, n=len(m), ok_tokens=sum(int(a == b) for a, b in zip(dec, m)), igual=dec == m, tiers=tiers, seg=round(time.time() - t0)))
        json.dump(est, open(f, "w"), indent=1)
        h = est["hechos"]; log(nombre, f"msg {i}", dec == m, f"| acumulado: mensajes {sum(x['igual'] for x in h)}/{len(h)}, tokens {sum(x['ok_tokens'] for x in h)}/{sum(x['n'] for x in h)}")
    h = est["hechos"]; est["resumen"] = dict(mensajes=len(h), mensajes_exactos=sum(x["igual"] for x in h), tokens=sum(x["n"] for x in h), tokens_ok=sum(x["ok_tokens"] for x in h))
    json.dump(est, open(f, "w"), indent=1); log("FIN", nombre, est["resumen"])

if PRUEBA:
    mod, state, W, Q, Qhat = montar(12, 11)
    fm = full(torch.tensor([nuevos[0]]), output_hidden_states=True).hidden_states[12][0].detach().numpy()
    log("auto-prueba: estado recortado == completo:", bool(np.allclose(fm, state(nuevos[0]), atol=1e-4)))
    experimento("prueba", nuevos[:2], 12, 11); sys.exit()
plan = [("A_generado_capa12_clave11", nuevos, 12, 11, True, False),
        ("B_generado_capa12_clave23", nuevos[:50], 12, 23, True, False),
        ("C_externo_capa12_clave11", ext, 12, 11, True, False),
        ("D_capa6", nuevos[:40], 6, 11, True, False), ("D_capa18", nuevos[:40], 18, 11, True, False), ("D_capa22", nuevos[:40], 22, 11, True, False),
        ("E_control_sin_clave", nuevos[:30], 12, 11, False, True)]
for p in plan:
    if SOLO and p[0].split("_")[0] not in SOLO.split(","): continue
    experimento(*p)
log("FIN etapa 11")

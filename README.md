# Translating "neuralese" back into text — a small, measured experiment

**By [Shell Force](https://shell-force.com)** · December 2026 · Code and data: MIT · DOI: [10.5281/zenodo.25662332](https://doi.org/10.5281/zenodo.25662332) · [Project page](https://shell-force.com/en/neuralese)

> English first, **español más abajo**.

## Why this exists

In December 2026 Microsoft's president, Brad Smith, warned that AI agents are starting to talk to each other in a language people can't understand, which he called *"neuralese"* ([Mashable coverage](https://mashable.com/tech/microsoft-warns-ai-communicating-in-secret-language), [TechRadar](https://www.techradar.com/ai-platforms-assistants/ai-is-slipping-beyond-our-control-microsoft-hits-the-ai-panic-button-and-says-agents-are-collaborating-in-neuralese-a-language-humans-dont-understand)). The word itself comes from UC Berkeley researchers (Andreas, Dragan, Klein, [*Translating Neuralese*](https://aclanthology.org/P17-1022/), ACL 2017, DOI 10.18653/v1/P17-1022, [arXiv:1704.06960](https://arxiv.org/abs/1704.06960)), whose goal was already to translate such messages into natural language.

We asked a small, concrete question: **if two agents pass each other raw hidden-state vectors instead of words, can a third party translate those vectors back into the exact original text?**

## What we did

- Model: `Qwen/Qwen2.5-0.5B-Instruct` (open, small, run on CPU). Both "agents" are the same model.
- The "neuralese" message is the hidden-state vector of each token at one layer (896 numbers per token).
- Optional "secret key": every vector is multiplied by a random rotation. The translator estimates that key from **50 known text–vector pairs** (a known-plaintext setting).
- Decoder: greedy, token by token. It accepts a word only if the model reproduces the received vector (relative distance < 0.1 %); if no candidate in a short list does, it widens the search (3,000 → 20,000 → full vocabulary).

## Results (final stage, with the correct key)

| Test | Exact messages | Correct tokens |
|---|---|---|
| A: layer 12, 200 model-generated messages | 200 / 200 | 7,801 / 7,801 |
| B: layer 12, a different key, 50 messages | 50 / 50 | 1,954 / 1,954 |
| C: 100 real, external texts (public Shell Force ads in es/en/pt) | 100 / 100 | 5,662 / 5,662 |
| D: layers 6, 18 and 22, 40 messages each | 40 / 40 each | 1,567 / 1,567 each |
| **E: control, wrong key, 30 messages** | **0 / 30** | **2 / 1,167** |

The control matters: without the right key the same decoder fails, so the 100 % is not an artefact of the exactness check.

It was **not** 100 % from the start. Earlier stages scored roughly 70–98 % per token and 0–83 % per message; the failures turned out to be a candidate-search problem, not a lost-information problem (see `REPORT_full_lab_log_es.md`, stages 1–10, all kept).

## Limits — please read

- **One small model, one layer at a time, same model on both sides.** Nothing here shows the same holds for large or closed models, or for different models talking to each other.
- The key is estimated from 50 known pairs. That is a known-plaintext attack setting, not discovering an unknown language from nothing.
- "Exact" counts messages after the search is widened until the vector matches. In test C the full-vocabulary search was needed for about 5.7 % of tokens (321 / 5,662), and it is slow on CPU (~45 min per message).
- Hidden states are already known to retain the input text. **This is not encryption and not a privacy guarantee**, and it says nothing about whether real agents are doing what Microsoft describes. Microsoft's post, as covered by the press above, gave no evidence on that point; we make no claim either way.

## Repository

- `results/` — raw JSON and logs of every stage (`stage11/` has the final tests).
- `scripts/` — `exp1.py` … `exp11.py`, one per stage. Paths like `/out/...` are the container paths we used.
- `REPORT_full_lab_log_en.md` / `REPORT_full_lab_log_es.md` — the full lab log in English and Spanish (the Spanish one is the original), including failed stages.

---

# Español

## Por qué existe

En diciembre de 2026 el presidente de Microsoft, Brad Smith, advirtió de que los agentes de IA empiezan a comunicarse entre sí en un lenguaje que las personas no entienden, al que llamó *"neuralese"* (cobertura de Mashable y TechRadar, arriba). La palabra viene de investigadores de la Universidad de Berkeley ([*Translating Neuralese*](https://aclanthology.org/P17-1022/), ACL 2017), que ya buscaban traducir esos mensajes a lenguaje natural.

Nos hicimos una pregunta pequeña y concreta: **si dos agentes se pasan vectores internos en vez de palabras, ¿puede un tercero traducirlos de vuelta al texto exacto?**

## Qué hicimos

- Modelo: `Qwen/Qwen2.5-0.5B-Instruct` (abierto, pequeño, en CPU). Los dos "agentes" son el mismo modelo.
- El mensaje "neuralese" es el vector interno de cada palabra en una capa (896 números).
- "Clave secreta" opcional: una rotación aleatoria de todos los vectores. El traductor la estima con **50 pares texto–vector conocidos**.
- Decodificador: palabra a palabra; acepta una palabra solo si el modelo reproduce el vector recibido (distancia relativa < 0,1 %); si no, amplía la búsqueda hasta todo el vocabulario.

## Resultados

Con la clave correcta: 200/200, 50/50, 100/100 (anuncios reales) y 40/40 por capa; **sin la clave: 0/30**. Las tablas están arriba. No fue 100 % desde el principio: las etapas anteriores dieron entre 70 y 98 % por palabra.

## Límites

Un solo modelo pequeño, una capa cada vez, mismo modelo en ambos lados, clave estimada con 50 pares conocidos. **No es cifrado ni garantía de privacidad**, y no demuestra nada sobre lo que hacen los agentes reales de los que habla Microsoft.

---
*Shell Force — [shell-force.com](https://shell-force.com)*

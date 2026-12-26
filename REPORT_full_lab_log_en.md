# Translating "neuralese" (vectors) back into text — full lab log (English)

Status: FINISHED on 2026-12-26 (stages 1–11). This is a translation of `REPORT_full_lab_log_es.md`, which is the original. Early tables are historical; the final result is in "Stage 11 — FINISHED" and in `README.md`. Failed and weaker stages are kept on purpose.

## Honest setup
- Two agents = the same small open model (Qwen2.5-0.5B-Instruct), on CPU, in a resource-limited container on a server.
  Closed models (Claude, ChatGPT) cannot be used: they do not expose their internal vectors.
- "Neuralese" channel = the hidden-state vector (896 numbers) of each token at one layer of the model.
- Goal: the translator must recover the original words EXACTLY from the vectors alone.
- Extra test: a "secret key" (a random rotation of all vectors) that the translator must work out from a few examples.

## Results so far (test messages the translator never saw)
| Stage | Method | Correct words | Messages 100 % identical |
|---|---|---|---|
| 1 | Linear map vector→word, layer 4 | 90 % | 2.5 % |
| 1 | Same, layer 8 | 85 % | 0 % |
| 2 | Analysis by synthesis (translator tries candidates with its own model and keeps the one that reproduces the vector), layer 8 | 86 % | 0 % |
| 3 | Candidates = linear map + model prediction, with cache, layer 24 | 98.3 % | 75 % (9 of 12) |
| 4 | Same + widen the search if nothing fits, layer 24 | 93 % | 75 % |
| 4 | Same, layer 24, with secret key (rotation) estimated from 20 messages | 74 % | 0 % |
| 5 | Analysis by synthesis, layer 12 (intermediate) | 96.2 % | 83 % (10 of 12) |

Note: the first test with a secret key gave 0 % because of my own mistake (I applied the rotation the wrong way round). Once fixed, estimating the key from only 20 messages gave 74 % of words: there are about 800 vectors to estimate a rotation in 896 dimensions, so there is not enough data. Stage 6 (finished, layer 12, key estimated from 50 messages): **96.2 % of words and 83.3 % of whole messages (10 of 12), with 71 widened searches**; that is, with enough data the secret key can be recovered and the result matches the keyless channel. 100 % not yet reached.

## What we learned
1. Translating word by word, independently, is not enough: a vector depends on its context.
2. Trying candidates with the model itself ("analysis by synthesis") works much better, but an early error drags the following ones down.
3. In the last layer several words can give nearly identical vectors, so there may be a real ceiling below 100 %. We tried intermediate layers, which keep more information about the word.

## Next (as written at the time)
- Layers 12 and 16, beam search, and checking the secret key.
- Final report with the "alphabet" (vector→token table per layer) and the comparison original text vs. translated text.

Files: `scripts/` (code of each stage), `results/` (JSON and logs).

## Stage 7 (layer 12, secret rotation + widened search)
Measured: 96.16 % of tokens and 83.3 % of messages exact (10 of 12). 100 % not reached.
Failures: message 1 (' amigo' → ' Cliente') and message 9 (' seguro' → ' segurança'). No improvement over stages 5/6.
Files: results/etapa7_capa12.json and .log

## Stage 8 (search over the whole vocabulary) — stopped, no result
After ~27 h only message 0 (of 12) had finished: a full search at every position is too slow on CPU (no GPU). I stopped it (container neuralese-exp8). There are no accuracy figures for this stage.

## Stage 9 (diagnosis)
Instead of repeating everything, we measured only the two failing messages (1 and 9), with the correct prefix, the distance to all ~151,000 words, and the rank of the true word. It would tell whether the failure was in the search or in the estimated rotation. Output: /out/etapa9_diagnostico.json

## Stage 9 (diagnosis) — result
With the correct prefix and searching all ~151,000 words, the true word ranks **first** in both failing messages:
- msg 1: ' amigo', relative distance 2.2e-6 (the 2nd, ' amigos', is much farther).
- msg 9: ' seguro', relative distance 1.8e-6.
Measured conclusion: the vector does contain the exact information and the estimated rotation is accurate (error ~1e-10). The failures in stages 5–7 were a **candidate-search** problem (the true word was not among the pre-selected candidates), not a rotation problem.

## Stage 10 — RESULT: 100 % measured (with conditions)
Model Qwen2.5-0.5B-Instruct, layer 12, 12 test messages (469 tokens), key = secret rotation estimated from 50 different training messages.
- Tokens translated correctly: **469 / 469 (100 %)**.
- Whole messages exact: **12 / 12 (100 %)**.
- The decoder accepts a word only if it reproduces the received vector at a distance < 0.1 % of its norm; if no word in the short list does, it widens to 3,000 and, as a last resort, to the whole vocabulary (151,936). This happened 3 times (msg 1 pos 1; msg 9 pos 8 and 14). Each full search takes ~20 min on CPU.
- Files: results/etapa10_capa12.json and .log, script exp10.py. Prior diagnosis: stage 9 (the true word ranks first, distance ~1e-6).
Limitations (no exaggeration): a single small model, a single layer, only 12 test messages; the receiver needs the same model and the estimated key; this is not proof that it works with large models or real messages. The 100 % here means 12 of 12 on this set.

## Stage 11 — broad validation (progress notes, 2026-12-24)
Same decoder as stage 10 (accept a word only if it reproduces the vector at distance < 0.1 % of the norm; widen the shortlist → 3,000 → 20,000 → full vocabulary). The key is estimated from 50 known text–vector pairs; tests use messages not used to estimate it. Model Qwen2.5-0.5B-Instruct.

Intermediate notes, kept for transparency:
- Widened search was needed for 0.7 % of tokens in A (57 of 7,801), 0.8 % in B (16 of 1,954), 0.7 % in D-layer 6 (11 of 1,567), 0.6 % in D-layer 18 (10 of 1,567) and 1.0 % in D-layer 22 (16 of 1,567). So these are no longer "100 % from the short list".
- On external text (C, real ads) the short list solved only 83 % of tokens (1,397 / 1,681) at the time of that note; 106 tokens (6.3 %) needed a full-vocabulary search. That is why C is slow (~45–54 min per message).
- The 100 % counts exact messages after widening the search until a match. It does not measure how many attempts an attacker would make without the exactness check.
- Control E (no key) finished: 0 of 30 messages and 2 of 1,167 tokens, as expected: without the correct key the decoder does not recover the text, so the 100 % of A–D is not an artefact of the verification.

## Stage 11 — FINISHED (updated 2026-12-26 ~10:00 UTC)
| Test | Exact messages | Correct tokens |
|---|---|---|
| A: layer 12, key 11, 200 generated messages | 200 / 200 | 7,801 / 7,801 |
| B: layer 12, OTHER key (23), 50 messages | 50 / 50 | 1,954 / 1,954 |
| C: 100 real Shell Force ads (external text) | 100 / 100 | 5,662 / 5,662 |
| D: layers 6 / 18 / 22, 40 messages each | 40/40 in each layer | 1,567 / 1,567 in each layer |
| E: control WITHOUT the correct key, 30 messages | 0 / 30 | 2 / 1,167 |

Honest reading:
- With the correct key, every test gives 100 % of messages and tokens, with no failure. The control E (wrong key) fails as it should: the 100 % is not an artefact of the verification.
- In C (external text) a full-vocabulary search was needed 321 times (log line "búsqueda completa", over 5,662 tokens, ~5.7 %); it is slow (CPU, ~45 min per message).
- The 100 % counts exact messages after widening the search until the vector matches; it does not measure how many attempts an attacker would make without that check.
- Limits: a single small model (Qwen2.5-0.5B-Instruct), key estimated from 50 known text–vector pairs (a known-plaintext setting; it is already known that hidden states allow recovering the text), same model on both sides. Not tested with large models or other model families. This is NOT encryption and NOT a privacy guarantee.
Data: results/stage11/*.json; logs: etapa11_a.log, etapa11_b.log, etapa11_e.log; script: exp11.py.

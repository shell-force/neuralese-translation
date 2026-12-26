# Traducir "neuralese" (vectores) a texto — registro completo de laboratorio (español, original)

Estado: FINALIZADO a 2026-12-26 (etapas 1–11). Hay traducción al inglés en `REPORT_full_lab_log_en.md`. Las tablas de arriba son históricas; el resultado final está en "Etapa 11 — TERMINADA" y en README.md.

## Planteamiento honesto
- Dos agentes = el mismo modelo abierto pequeño (Qwen2.5-0.5B-Instruct), en CPU, en un contenedor limitado del servidor.
  No se pueden usar modelos cerrados (Claude, ChatGPT): no dejan ver sus vectores internos.
- Canal "neuralese" = el estado oculto (vector de 896 números) de cada palabra en una capa del modelo.
- Objetivo: que el traductor recupere EXACTAMENTE las palabras originales a partir solo de los vectores.
- Prueba extra: una "clave secreta" (rotación aleatoria de todos los vectores) que el traductor debe deducir con pocos ejemplos.

## Resultados hasta ahora (mensajes de prueba que el traductor nunca vio)
| Etapa | Método | Palabras correctas | Mensajes idénticos al 100 % |
|---|---|---|---|
| 1 | Mapa lineal vector→palabra, capa 4 | 90 % | 2,5 % |
| 1 | Igual, capa 8 | 85 % | 0 % |
| 2 | Análisis por síntesis (el traductor prueba candidatos con su propio modelo y se queda con el que reproduce el vector), capa 8 | 86 % | 0 % |
| 3 | Candidatos = mapa lineal + predicción del modelo, con caché, capa 24 | 98,3 % | 75 % (9 de 12) |
| 4 | Igual + ampliar búsqueda si nada encaja, capa 24 | 93 % | 75 % |

| 4 | Igual, capa 24, con clave secreta (rotación) estimada con 20 mensajes | 74 % | 0 % |
| 5 | Análisis por síntesis, capa 12 (intermedia) | 96,2 % | 83 % (10 de 12) |

Nota: la primera prueba con clave secreta dio 0 % por un error mío (apliqué la rotación al revés). Corregido, con solo 20 mensajes para estimar la clave dio 74 % de palabras: hay unos 800 vectores para estimar una rotación de 896 dimensiones, faltan datos. Etapa 6 (terminada, capa 12, clave estimada con 50 mensajes): **96,2 % de palabras y 83,3 % de mensajes completos (10 de 12), con 71 búsquedas ampliadas**; es decir, con datos suficientes la clave secreta se recupera y el resultado iguala al canal sin clave. Aún no se llega al 100 %.

## Qué se ha aprendido
1. Una traducción "palabra a palabra" independiente no basta: el vector depende del contexto.
2. Funciona mucho mejor probando candidatos con el propio modelo ("análisis por síntesis"), pero un error temprano arrastra a los siguientes.
3. En la última capa varias palabras pueden dar vectores casi iguales: puede haber un límite real por debajo del 100 %. Se está probando con capas intermedias (que conservan más información de la palabra).

## Siguiente
- Capa 12 y 16 (en marcha), búsqueda con vuelta atrás (beam search) y comprobar la clave secreta.
- Informe final con el "alfabeto" (tabla vector→token por capa) y la comparación texto original vs. traducido.

Archivos: `scripts/` (código de cada etapa), `resultados/` (JSON y registros).

## Etapa 7 (capa 12, rotación secreta + búsqueda ampliada)
Resultado medido: 96,16 % de tokens y 83,3 % de mensajes exactos (10 de 12). No se alcanza el 100 %.
Fallos: mensaje 1 (' amigo' → ' Cliente') y mensaje 9 (' seguro' → ' segurança'). Sin mejora respecto a etapa 5/6.
Archivos: resultados/etapa7_capa12.json y .log

## Etapa 8 (búsqueda en todo el vocabulario) — detenida, sin resultado
Tras ~27 h solo había terminado el mensaje 0 (de 12): la búsqueda completa en cada posición es demasiado lenta en CPU (sin GPU). Detenida por mí (contenedor neuralese-exp8). No hay cifras de acierto de esta etapa.

## Etapa 9 (diagnóstico, en curso)
En lugar de repetir todo, se mide solo en los dos mensajes que fallan (1 y 9), con el prefijo correcto, la distancia de las ~151.000 palabras y en qué puesto queda la palabra verdadera. Dirá si el fallo es de búsqueda o de la rotación estimada. Resultados: /out/etapa9_diagnostico.json

## Etapa 9 (diagnóstico) — resultado
Con el prefijo correcto y buscando en las ~151.000 palabras, la palabra verdadera queda en el **puesto 1** en los dos mensajes que fallaban:
- msg 1: ' amigo', distancia relativa 2,2e-6 (la 2ª, ' amigos', queda mucho más lejos).
- msg 9: ' seguro', distancia relativa 1,8e-6.
Conclusión medida: el vector sí contiene la información exacta y la rotación estimada es precisa (error ~1e-10). El fallo de las etapas 5–7 era de **búsqueda de candidatos** (la palabra verdadera no estaba entre los candidatos preseleccionados), no de la rotación.

## Etapa 10 (en curso)
Decodificación voraz con comprobación de exactitud: acepta un candidato solo si reproduce el vector (distancia < 0,1 % de la norma); si no, amplía a 3000 y, en último caso, a todo el vocabulario. Script: resultados/exp10.py. Aún sin cifras.

## Etapa 10 — RESULTADO: 100 % medido (con condiciones)
Modelo Qwen2.5-0.5B-Instruct, capa 12, 12 mensajes de prueba (469 tokens), clave = rotación secreta estimada con 50 mensajes de entrenamiento distintos.
- Tokens traducidos bien: **469 / 469 (100 %)**.
- Mensajes completos exactos: **12 / 12 (100 %)**.
- El decodificador acepta una palabra solo si reproduce el vector recibido con distancia < 0,1 % de su norma; si ninguna de la lista corta lo logra, amplía a 3000 y, en último caso, a todo el vocabulario (151.936). Esto ocurrió 3 veces (msg 1 pos 1; msg 9 pos 8 y 14). Cada búsqueda completa tarda ~20 min en CPU.
- Archivos: resultados/etapa10_capa12.json y .log, script exp10.py. Diagnóstico previo: etapa 9 (la palabra verdadera queda en el puesto 1 con distancia ~1e-6).
Limitaciones (sin exagerar): un solo modelo pequeño, una sola capa, solo 12 mensajes de prueba; el receptor necesita el mismo modelo y la clave estimada; no es una prueba de que funcione con modelos grandes ni con mensajes reales. El 100 % aquí significa 12 de 12 en este conjunto.

## Etapa 11 - validación amplia (EN CURSO, actualizado 2026-12-24 09:50 UTC)
Mismo decodificador de la etapa 10 (acepta una palabra solo si reproduce el vector con distancia < 0,1 % de la norma; amplía lista corta -> 3000 -> 20000 -> vocabulario completo). La clave se estima con 50 pares texto-vector conocidos; se prueba con mensajes no usados para estimarla. Modelo Qwen2.5-0.5B-Instruct.

| Prueba | Mensajes exactos | Tokens correctos | Nota |
|---|---|---|---|
| A: capa 12, clave 11, 200 mensajes generados | 200 / 200 | 7801 / 7801 | terminada |
| B: capa 12, OTRA clave (23), 50 mensajes | 50 / 50 | 1954 / 1954 | terminada |
| D: capa 6, 40 mensajes | 40 / 40 | 1567 / 1567 | terminada |
| D: capa 18, 40 mensajes | 40 / 40 | 1567 / 1567 | terminada |
| D: capa 22, 40 mensajes | 40 / 40 | 1567 / 1567 | terminada |
| C: 100 anuncios reales de Shell Force (texto externo) | 27 / 27 hechos | 1681 / 1681 | EN CURSO (27 de 100) |
| E: control sin clave (30 mensajes) | pendiente | pendiente | lanzada 2026-12-24 en contenedor propio |

Lectura honesta:
- Todo lo medido hasta ahora da 100 % (sin ningún fallo), pero ya NO es 100 % "de la lista corta": la búsqueda ampliada fue necesaria en 0,7 % de los tokens en A (57 de 7801), 0,8 % en B (16 de 1954), 0,7 % en D-capa 6 (11 de 1567), 0,6 % en D-capa 18 (10 de 1567) y 1,0 % en D-capa 22 (16 de 1567).
- En texto externo (C, anuncios reales) la lista corta resuelve solo el 83 % de los tokens (1397 / 1681); el resto necesita ampliar, y 106 tokens (6,3 %) exigieron buscar en todo el vocabulario. Por eso C es lento (media ~54 min por mensaje; faltan 73 mensajes, ~66 h si no cambia el ritmo).
- Cuidado al interpretar: el 100 % cuenta mensajes exactos tras ampliar la búsqueda hasta acertar. No mide cuántos intentos haría un atacante sin la verificación de exactitud.
- Pendiente: terminar C, resultado del control E (debería fallar sin la clave correcta; si no falla, algo está mal en el diseño), y la comparación final. No se ha probado con modelos grandes ni más de una familia de modelo.
- Límites sin cambios: modelo pequeño, clave estimada con 50 pares conocidos (ataque de texto conocido; ya se sabe que los estados ocultos permiten recuperar el texto), mismo modelo a ambos lados.
Datos: resultados\etapa11\*.json; logs: resultados\etapa11_a.log, etapa11_b.log; script: resultados\exp11.py.

### Actualización 2026-12-25 (09:40 UTC)
- C sigue sin ningún fallo: 67 de 100 mensajes exactos (3904 de 3904 tokens). Ritmo ~45 min por mensaje; faltan 33 (~25 h si no cambia).
- E (control sin clave) terminó: 0 de 30 mensajes y 2 de 1167 tokens. Es el resultado esperado: sin la clave correcta el decodificador no recupera el texto, así que el 100 % de A-D no es un artefacto de la verificación.
- No se lanza etapa nueva: el contenedor neuralese-exp11b sigue ocupando los 3 CPU permitidos.

## Etapa 11 — TERMINADA (actualizado 2026-12-26 ~10:00 UTC)
| Prueba | Mensajes exactos | Tokens correctos |
|---|---|---|
| A: capa 12, clave 11, 200 mensajes generados | 200 / 200 | 7801 / 7801 |
| B: capa 12, OTRA clave (23), 50 mensajes | 50 / 50 | 1954 / 1954 |
| C: 100 anuncios reales de Shell Force (texto externo) | 100 / 100 | 5662 / 5662 |
| D: capa 6 / capa 18 / capa 22, 40 mensajes cada una | 40/40 en cada capa | 1567 / 1567 en cada capa |
| E: control SIN la clave correcta, 30 mensajes | 0 / 30 | 2 / 1167 |

Lectura honesta:
- Con la clave correcta, todas las pruebas dan 100 % de mensajes y de tokens, sin ningún fallo. El control E (clave equivocada) falla como debe: el 100 % no es un artefacto de la verificación.
- En C (texto externo) hizo falta buscar en todo el vocabulario en 321 ocasiones (línea "búsqueda completa" del registro, sobre 5662 tokens, ~5,7 %); es lento (CPU, ~45 min por mensaje).
- El 100 % cuenta mensajes exactos tras ampliar la búsqueda hasta que el vector coincide; no mide cuántos intentos haría un atacante sin esa verificación.
- Límites: un solo modelo pequeño (Qwen2.5-0.5B-Instruct), clave estimada con 50 pares texto-vector conocidos, mismo modelo en ambos lados. No probado con modelos grandes ni otras familias. Los estados ocultos ya permiten recuperar el texto, por lo que esto NO es cifrado ni garantía de privacidad.
Datos: resultados\etapa11\*.json; registros: etapa11_a.log, etapa11_b.log, etapa11_e.log; script: exp11.py.

# Certificación — FEAT-tokenizador-bpe (Tokenizador BPE desde cero)

needId: NEC-mxqhzqwo-ljwn08 · Need v1 · Module Spec v1 · Breakdown v1 · PR Plan v1
Estado: **pendiente de firma de Uriel**

## Qué podemos hacer ahora

Entrenar un tokenizador BPE propio sobre cualquier texto, convertir cualquier frase en números
y de vuelta (idéntica), guardarlo y cargarlo en formato GPT-2, todo desde Python o desde la
terminal. Es la entrada de datos que necesitará el Transformer (fase 2).

## Qué se prometió y qué se comprobó

| Criterio (Module Spec v1, A.6) | Evidencia | Resultado |
|---|---|---|
| AC-ejemplo-mano: s+t, e+st, o+w, l+ow | `tests/test_bpe_entrenamiento.py` | ✓ |
| AC-incremental-igual | test sobre corpus de prueba + 100 fusiones en TinyStories | ✓ |
| AC-roundtrip (tildes, ñ, emojis, \r\n, vacía, <\|endoftext\|>) | `tests/test_tokenizer.py` | ✓ |
| AC-gpt2: mismos ids que tiktoken con el vocabulario oficial | `test_igual_que_gpt2` (7 frases) | ✓ |
| AC-especiales | `test_endoftext_es_un_unico_id_y_no_se_pega` | ✓ |
| AC-guardar-cargar | `test_guardar_y_cargar_no_cambia_nada` | ✓ |
| AC-errores (vocab pequeño, fichero, id desconocido) | tests de bpe, tokenizer y cli | ✓ |
| AC-tinystories + NFR-tiempo (≤ 5 min) | comando train: **16,3 s** | ✓ |
| NFR-memoria (≤ 4 GB) | `/usr/bin/time -v`: **99 MB** | ✓ |
| NFR-tests (≤ 60 s) | `uv run pytest`: 26 passed en ~2,3 s | ✓ |
| « the», « Once», « upon» = 1 token; rara = varias | encode real (`hepatotoxicity` → 7 piezas) | ✓ |

Fichas del sistema: 3 (CU-entrenar-tokenizador v2, CU-tokenizar-texto, INF-formato-tokenizador),
validador en verde (27 anclas). Recorridos: las dos fábricas se volvieron a ejecutar sobre
`main` (2026-12-17) y su salida coincide con lo publicado (TK-3, salvo el tiempo de reloj).

## Entregas

| Ticket | PR | Issue |
|---|---|---|
| TK-1 Suite de pruebas y datos | #6 | #3 |
| TK-2 Entrenamiento BPE | #7 | #4 |
| TK-3 Codificar, decodificar, guardar y comandos | #8 | #5 |

## Validación (Pasos 7–9)

- Paso 7 (revisión adversarial): **no se hizo**, según PR Plan v1 (rigor 1, sin piezas sensibles).
- Paso 8 (checks): suite local en verde en `main`; no hay CI en GitHub Actions en este repo.
- Paso 9 (review humana): Uriel revisó cada PR con su recorrido y pidió el merge.

## Parada completa (TK-3)

Hoja: `docs/partial_test/tokenizador-bpe.md`. Uriel pidió el merge tras revisar los recorridos;
**no reportó en el chat haber ejecutado él la hoja** (entrenar y probar sus frases). Queda como
residual: puede hacerse en cualquier momento sobre `main`.

## Residuales y riesgos aceptados

- RT-4: la comparación con GPT-2 necesita red la primera vez (sin red, el test se salta).
- RT-5: el fichero se lee entero en memoria; para los 2 GB de TinyStories hará falta streaming (fase 3).
- Tokenizador solo en inglés; un tokenizador de dominio (mates/medicina) queda anotado para la fase 5.
- Incidente de proceso: la API de GitHub falló al mergear #7; se mergeó en local y por el camino se
  borró la rama remota, que se restauró sin pérdida. `__pycache__` se coló en TK-1/TK-2 y se retiró en TK-3.

## Firma

- [ ] Uriel certifica que la FEAT cumple la necesidad v1 (o firma los residuales de arriba).

# Recorrido — TK-gpu-1: las promesas de la fase 3

> 🎬 **Explicación visual principal**: [`docs/visual/fase3-promesas.html`](../visual/fase3-promesas.html) (se regenera con `uv run python scripts/visual_suite_gpu.py`).
>
> Tests: [`tests/test_f3_gpu.py`](../../tests/test_f3_gpu.py) · Esqueleto: [`src/llm/device.py`](../../src/llm/device.py), [`src/llm/compare.py`](../../src/llm/compare.py) · Issue #39 · FEAT #38

**En una frase.** Escribimos las 17 promesas de la fase 3 como tests. Dos son guardias que ya pasan: en la CPU, las pérdidas y el recorte tienen que dar exactamente lo mismo que hoy. Las otras 15 quedan pendientes, para que el mismo código entrene en la GPU, prepare todos los cuentos y compare entrenamientos. Con «FLOP ≈ 6 × parámetros × tokens», la ley de escala cuesta unas 2 h de GPU.

## La salida real

```bash
uv run python scripts/fabrica_suite_gpu.py
```

```text

━━ guardia (ya en verde)
   test_en_cpu_las_perdidas_son_las_de_antes
        AC-cpu-identico (guardia): ya pasa hoy y tiene que seguir pasando tras TK-gpu-2.
   test_el_recorte_da_lo_mismo_que_antes
        AC-clip (guardia): misma norma y mismos gradientes, recorte o no.

━━ TK-gpu-2
   test_en_cpu_fp32_pidiendolo_explicitamente_tambien
        AC-cpu-identico: con device=cpu y precisión float32 explícitos, los mismos números exactos.
   test_bf16_en_cpu_se_queda_cerca_de_fp32
        AC-bf16-cpu: las multiplicaciones en 16 bits; la pérdida, finita y a menos de 0,05 de la de fp32.
   test_un_checkpoint_se_carga_en_el_dispositivo_pedido
        AC-checkpoint-device: map_location al leer; los pesos llegan iguales.
   test_auto_sin_gpu_elige_cpu_y_32_bits
        BEH-train-gpu: auto = GPU si hay; si no, CPU con float32.
   test_auto_en_gpu_con_bf16_elige_bf16
        BEH-train-gpu: en una GPU que soporta bf16, auto = bfloat16.
   test_pedir_gpu_sin_gpu_da_un_error_claro
        ERR-sin-gpu.
   test_bf16_en_una_gpu_sin_bf16_da_un_error_claro
        ERR-sin-bf16: el mensaje sugiere fp32.
   test_perplejidad_con_ventanas_mas_cortas_que_el_contexto
        AC-window / R-comparar-128: ventanas de 8 en un modelo de contexto 16 = la cuenta a mano.
   test_los_flags_de_tamano_crean_el_modelo_pedido
        AC-tamano: el modelo pedido queda en run.json y generate/evaluate lo reconstruyen solos.

━━ TK-gpu-3
   test_preparar_en_paralelo_da_exactamente_los_mismos_tokens
        AC-prepare: 1 trabajador = 4 trabajadores.
   test_validation_from_copia_la_validacion_y_entrena_con_todo
        BEH-datos-completos / R-validacion-comun: todo el fichero para entrenar; la validación de siempre, byte a byte.
   test_validation_from_inexistente_da_un_error_claro
        ERR-validacion.
   test_comando_prepare_con_workers_y_validation_from
        BEH-datos-completos desde la línea de comandos.

━━ TK-gpu-4
   test_compare_resume_un_entrenamiento
        BEH-barrido: parámetros, tokens vistos, validación final y minutos de un entrenamiento.
   test_comando_compare_imprime_la_tabla_y_guarda_json
        BEH-barrido desde la línea de comandos.

━━ Pérdidas de referencia (10 pasos en CPU, código de antes): [5.828734397888184, 5.808666706085205, 5.707415580749512, 5.707359790802002, 5.748167514801025, 5.739544868469238, 5.727832317352295, 5.825669765472412, 5.757162094116211, 5.798702239990234]

━━ Ley de escala: 4 tamaños con contexto 256 y 20 tokens por parámetro
   XS: d= 64 capas=2 cabezas=2 d_ff= 192 →  1,386,816 parámetros (92% en las tablas de palabras) ·  27,736,320 tokens · 2.31e+14 FLOP · 4.6 min a 100,000 tokens/s · 0.05 USD
    S: d=128 capas=4 cabezas=4 d_ff= 384 →  3,413,120 parámetros (75% en las tablas de palabras) ·  68,262,400 tokens · 1.40e+15 FLOP · 11.4 min a 100,000 tokens/s · 0.13 USD
    M: d=256 capas=6 cabezas=4 d_ff= 768 → 10,235,136 parámetros (50% en las tablas de palabras) · 204,702,720 tokens · 1.26e+16 FLOP · 34.1 min a 100,000 tokens/s · 0.4 USD
    L: d=384 capas=6 cabezas=6 d_ff=1024 → 18,301,824 parámetros (42% en las tablas de palabras) · 366,036,480 tokens · 4.02e+16 FLOP · 61.0 min a 100,000 tokens/s · 0.71 USD
   total: 111.1 min ≈ 1.29 USD (a 0.7 USD/h, estimado)

━━ Velocidad en esta CPU (runs/tiny, mediana): 4,138 tokens/s · pedido a la GPU: 100,000 tokens/s (24 veces más)

━━ 90 passed, 15 xfailed in 31.27s
```

## Qué mirar

- **Guardias:**
  - Las pérdidas de 10 pasos se apuntaron con el código de hoy, con todas sus cifras. El PR 2 tiene que reproducirlas **exactamente** en la CPU.
  - El test del recorte lleva una copia literal del `clip_gradient_norm` de hoy y compara con él.
- **Pendientes estrictas:**
  - Un test de API solo cuenta como «pendiente» si falla por el esqueleto (`NotImplementedError`) o por una firma que aún no existe (`TypeError`). Cualquier otro error lo pone en rojo.
  - Los tests de comandos (`llm.train`, `llm.data`, `llm.compare`) aceptan cualquier fallo mientras estén pendientes.
- **El esqueleto no toca piezas ancladas:** solo hay dos archivos nuevos, `device.py` y `compare.py`. Así se evita la desviación del PR #31.
- **Coste:**
  - En los modelos pequeños, casi todo son las tablas de palabras: el 92 % en XS.
  - El modelo L (18,3 M parámetros y 366 M tokens) cuesta ≈ 61 min a 100.000 tokens/s.
  - En la CPU de casa, a ≈ 4.100 tokens/s, serían ≈ 1 día.

---

# Parte 2 — El código

## Los marcadores (`tests/conftest.py`)

```python
def pendiente_f3(ticket):
    return pytest.mark.xfail(strict=True, raises=(NotImplementedError, TypeError), reason=f"Se implementa en TK-gpu-{ticket}")
```

`strict=True` hace que, si un test pendiente empieza a pasar sin quitarle la marca, la suite se ponga en rojo. Así nunca se queda una promesa cumplida sin anotar.

## El esqueleto

```python
def pick_device(name="auto") -> torch.device:      # src/llm/device.py
    raise NotImplementedError("TK-gpu-2")

def summarize_run(run_dir) -> dict:                 # src/llm/compare.py
    raise NotImplementedError("TK-gpu-4")
```

El vigilante de atajos ya mira también estos dos archivos.

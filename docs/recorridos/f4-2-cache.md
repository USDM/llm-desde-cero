# Recorrido — TK-inferencia-2: el KV cache

> 🎬 **Explicación visual principal**: [`docs/visual/cache.html`](../visual/cache.html) (se regenera con `uv run python scripts/visual_cache.py`).
>
> Código: [`model/attention.py`](../../src/llm/model/attention.py) (`KVCache`) · [`model/transformer.py`](../../src/llm/model/transformer.py) (`GenerationCache`) · [`model/generation.py`](../../src/llm/model/generation.py) (`generate_with_cache`) · Issue #28 · Ficha: [KV cache](../sistema/infraestructura/kv-cache.md)

**En una frase.** Al escribir, cada palabra nueva necesita las claves y valores de todas las
anteriores; en vez de recalcularlas en cada vuelta, se guardan en una caché (una por bloque) y
solo se calcula la palabra nueva: 62 veces menos trabajo, el **mismo texto**, y en esta CPU
compartida entre **2,0× y 3,8×** más rápido (dentro de la ventana de 128 tokens).

## La salida real

```bash
uv run python scripts/fabrica_cache.py
uv run python scripts/medir_cache.py runs/tiny 120 9   # solo la medida de velocidad
```

```text
COMIENZO 'Once upon a time' → [427, 437, 259, 396] · modelo del paso 702 · contexto 128

━━ Vuelta 1 (elige ',')
   sin caché entra:  Once ␣upon ␣a ␣time   (4 posiciones)
   con caché entra:  Once ␣upon ␣a ␣time   (posición [0, 1, 2, 3])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 4, 32] · diferencia máxima de puntuaciones 0.0e+00

━━ Vuelta 2 (elige '␣there')
   sin caché entra:  Once ␣upon ␣a ␣time ,   (5 posiciones)
   con caché entra:  ,   (posición [4])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 5, 32] · diferencia máxima de puntuaciones 4.8e-06

━━ Vuelta 3 (elige '␣was')
   sin caché entra:  Once ␣upon ␣a ␣time , ␣there   (6 posiciones)
   con caché entra:  ␣there   (posición [5])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 6, 32] · diferencia máxima de puntuaciones 6.7e-06

━━ Vuelta 4 (elige '␣a')
   sin caché entra:  Once ␣upon ␣a ␣time , ␣there ␣was   (7 posiciones)
   con caché entra:  ␣was   (posición [6])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 7, 32] · diferencia máxima de puntuaciones 9.5e-06

━━ Vuelta 5 (elige '␣little')
   sin caché entra:  Once ␣upon ␣a ␣time , ␣there ␣was ␣a   (8 posiciones)
   con caché entra:  ␣a   (posición [7])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 8, 32] · diferencia máxima de puntuaciones 4.3e-06

━━ Vuelta 6 (elige '␣girl')
   sin caché entra:  Once ␣upon ␣a ␣time , ␣there ␣was ␣a ␣little   (9 posiciones)
   con caché entra:  ␣little   (posición [8])
   caché del bloque 0 (ya con la palabra nueva): claves [1, 4, 9, 32] · diferencia máxima de puntuaciones 2.9e-06

━━ Trabajo para 120 tokens nuevos (posiciones que pasan por el modelo)
   sin caché: 7.620 · con caché: 123 → 62 veces menos

━━ La ventana: con 128 de contexto y 4 de comienzo, la caché se usa hasta la vuelta 125; después, como sin caché

━━ Medido (9 tandas alternadas, 4 hilos, con otros programas usando la CPU)
   mejor tanda: sin 0.916 s (131.0 tokens/s) · con 0.349 s (343.4 tokens/s) → 2.62×
   mediana:     sin 1.197 s · con 0.473 s → 2.53× · ¿texto idéntico? True
   rango observado en otras mediciones: entre 2,0× y 3,8× (mejor tanda de 9, en 4 mediciones distintas)
```

## Qué mirar

- **Vuelta 2 en adelante:** sin caché entran 5, 6, 7… posiciones; con caché, **una**. Y la caché del
  bloque 0 crece una fila por vuelta: `[1, 4, 5, 32]`, `[1, 4, 6, 32]`…
- **Diferencia máxima ≈ 0,00001** entre las puntuaciones con y sin caché: error de redondeo; ninguna
  palabra cambia.
- **62 veces menos posiciones**, pero solo ~2–4× más rápido: cada vuelta tiene un coste fijo (los 4
  bloques, la capa de salida de 10.000 palabras, elegir…) que con un modelo tan pequeño pesa mucho.

## Una mejora en el camino: reservar el espacio una vez

La primera versión añadía cada fila con `torch.cat`, que **copia toda la tabla** en cada vuelta.
Medido: **2,2×**. Reservando el espacio una vez y escribiendo cada fila en su sitio: **3,8×** en la
misma medición. Es lo que hacen las implementaciones reales.

---

# Parte 2 — El código

## `KVCache.append`

```python
        if self._reserved_keys is None:  # primera vez: reservar el espacio completo
            self._reserved_keys = torch.empty(batch, heads, self.capacity, head_dim, …)
        end = self._length + new_positions
        self._reserved_keys[:, :, self._length:end] = new_keys   # escribir las filas nuevas en su sitio
        …
        self.keys = self._reserved_keys[:, :, :end]               # vista: sin copiar nada
```

## La atención con caché (`MultiHeadSelfAttention.forward`)

```python
        first_position = cache.length if cache is not None else 0
        new_positions = torch.arange(first_position, first_position + sequence_length)
        …   # q, k, v solo de lo nuevo; RoPE con new_positions
        if cache is not None:
            keys, values = cache.append(keys, values)          # las guardadas + las nuevas
        key_positions = torch.arange(keys.shape[-2])
        mask = key_positions[None, :] <= new_positions[:, None]   # cada consulta: claves de su posición o anteriores
```

Sin caché, `first_position` es 0 y la máscara es el mismo triángulo de siempre.

## `generate_with_cache`

1. El comienzo entra de una vez y llena la caché.
2. Cada palabra elegida entra **sola**, con la caché.
3. Si la caché ya no tiene sitio (texto más largo que el contexto), `cache = None` y se sigue
   **como sin caché** (los últimos 128 tokens), para que el texto sea idéntico.

`llm.generate` la usa por defecto; `--no-cache` para comparar y `--timing` para ver los tokens/s.

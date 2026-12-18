# Especificación — Inferencia rápida y evaluación

Modalidad: automático + ahorro · Rigor 1 · Sin IA de producto.

## A.1 — Qué verás y harás

- `llm.generate` gana **--top-k**, **--top-p**, **--no-cache** y **--timing** (cuántos tokens por segundo).
  Por defecto usa la caché.
- Un comando nuevo, **`llm.evaluate --run runs/tiny`**, imprime una fila por checkpoint (0, 200, 400,
  600, 702): pérdida, **perplejidad**, aciertos del **examen** (primera opción y entre las 5 favoritas) y tiempo.

Reglas:
- **Con y sin caché sale exactamente el mismo texto.**
- La caché se usa mientras el texto cabe en los 128 tokens de contexto; al pasarlo, cada palabra se
  calcula como hoy, para no cambiar el resultado.
- La caché guarda, en cada bloque, las claves (ya giradas) y los valores de las palabras leídas; en
  cada vuelta solo se calcula la palabra nueva.
- Al elegir: ÷ temperatura → **top-k** (solo las k mejores) → **top-p** (solo las mejores hasta sumar
  p) → porcentajes → azar.
- **Perplejidad** = e^(pérdida media) en 65.536 predicciones de validación.
- **Examen**: 100 preguntas, siempre las mismas: 32 tokens de un cuento de validación y la palabra
  siguiente tapada (palabras enteras de ≥ 3 letras).

## A.3 — Factibilidad (medido hoy)

Sin caché: **55 tokens/s**. Perplejidad del paso 702 en 200 ventanas: **22,9**. Con todas las ventanas
serían ~3,5 min por checkpoint: por eso 512 ventanas en lotes. Hay checkpoints 0, 200, 400, 600 y 702.

## A.4 — Diseño

Caché por bloque en la atención; una caché del modelo con una por bloque; las palabras nuevas
toman posiciones a partir de donde acaba la caché; el comienzo se procesa de una vez y luego se
avanza de una en una. top-k y top-p escritos a mano. Evaluación en `src/llm/evaluation.py` y comando
`llm.evaluate`.

## A.5 — Límites

Con caché, **≥ 3× más rápido** para 120 tokens; evaluar un checkpoint **≤ 60 s**; tests **≤ 90 s**.

## A.6 — Cómo sabremos que está hecho

- Procesar una frase de una vez = procesarla token a token con caché.
- Mismo texto con y sin caché, también pasando de la ventana.
- top-k = 1 equivale a temperatura 0; top-k = 5 nunca elige fuera de las 5 mejores.
- top-p con un ejemplo a mano ([50 % · 30 % · 15 % · 5 %] con p = 0,7 → solo las dos primeras).
- Un modelo que reparte igual entre V palabras tiene perplejidad V.
- El examen es siempre el mismo y un modelo que siempre acierta saca 100 %.
- Errores claros; el vigilante sigue en verde.
- **A mano:** velocidad con y sin caché, y la tabla de los 5 checkpoints, pegadas en el PR.

## A.7 — Puntos débiles

- Con caché, las cuentas cambian de orden y pueden diferir en la 6.ª cifra decimal; si eso cambiara
  alguna elección, lo diremos en vez de ocultarlo.
- La mejora de la caché se limita a la ventana de 128.
- La perplejidad se mide con una parte de la validación (65.536 predicciones).
- El examen puede preguntar nombres propios imposibles de adivinar; se aceptan y se muestran ejemplos.

## A.8 — Firma

Firmado por Uriel el 2026-12-18. Congelada v1.

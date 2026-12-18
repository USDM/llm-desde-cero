# Acta — Need FEAT-inferencia-evaluacion

## 2026-12-18 — Apertura

- Uriel firmó las certificaciones de las fases 1 y 2 (merge de #9 y #25) y pidió hacer la fase 4 en
  CPU antes de alquilar GPU para la fase 3. Respuesta: sí, ninguna pieza necesita GPU.
- need.create → NEC-mxt7unqk-lcncfx · FEAT-inferencia-evaluacion.
- Propuestos los cuatro campos como supuestos. Abierta Q-evaluacion (bloquea).
- Pendiente aparte (no entra en esta FEAT): «Cómo se conecta todo» con fórmulas en las páginas de
  la atención y del modelo completo.

## 2026-12-18 — Cierre
- Uriel: «sí, continúa» → Q-evaluacion = A (recomendada) y descripción dada por buena (sin IA de producto).
- Corrección antes del freeze (error de redacción de Claude, explicado a Uriel): «300 palabras» → «hasta
  llenar el contexto (≈ 120 tokens)». Con contexto 128, la caché no se puede reutilizar más allá de la
  ventana sin cambiar el texto. Añadido como supuesto.
- Congelada en specs/FEAT-inferencia-evaluacion/01-need-v1.*. Paso 2 en automático + ahorro.

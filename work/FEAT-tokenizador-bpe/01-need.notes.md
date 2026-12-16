# Acta — Need FEAT-tokenizador-bpe

## 2026-12-16 — Apertura

- Uriel decidió trabajar el repo con la metodología: Claude escribe el código en PRs
  explicados, Uriel revisa y pregunta en comentarios; merge lo hace Uriel (o lo pide).
- need.create → NEC-mxqhzqwo-ljwn08 · FEAT-tokenizador-bpe.
- Propuestos los cuatro campos como supuestos.
- Abierta Q-corpus (bloquea).

## 2026-12-16 — Dudas de concepto y cierre

- Uriel preguntó por qué hay que «entrenar» un tokenizador y qué es TinyStories.
  Explicado: entrenar BPE = contar pares y fusionar (sin red neuronal); TinyStories =
  ~2 M cuentos sencillos en inglés (Microsoft, 2023).
- Uriel: entrenar el tokenizador sirve para adaptarlo al dominio (medicina, mates).
  Matizado: el tokenizador comprime, no entiende; gana eficiencia. Números dígito a dígito.
  **Interés anotado para la fase 5:** tokenizador de dominio (mates o medicina) y
  comparación de tokens por frase frente al de TinyStories.
- Q-corpus → A (recomendada).
- Uriel: «ok vamos a ello» → se toma como descripción dada por buena (sin IA) y firma.
  Need congelada en `specs/FEAT-tokenizador-bpe/01-need-v1.*`. Abierto Paso 2 (especificar).

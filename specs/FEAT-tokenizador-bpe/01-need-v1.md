# Need — Tokenizador BPE desde cero

**Problema.** Un modelo no lee letras, lee números. El repo aún no tiene nada que
convierta texto en tokens, y queremos entender esa pieza construyéndola, no usando
una librería.

**Para quién.** Uriel (aprende revisando el PR) y las fases siguientes del repo.

**Entra.** Entrenar un BPE a nivel de bytes, pre-tokenización estilo GPT-2,
`<|endoftext|>`, codificar/decodificar, guardar/cargar, tests y explicación.

**Fuera.** Optimizaciones avanzadas, tokenizador en español (fase 5), el modelo.

**Éxito.** Entrenas con un comando sobre la validación de TinyStories (22 MB,
10.000 tokens) en minutos, una frase con tildes o emojis
va a números y vuelve idéntica, y sabes explicar por qué las palabras frecuentes
ocupan un token y las raras varios.

**Decidido.** Q-corpus = A: validación de TinyStories y 10.000 tokens; el corpus
completo, en la fase 3.

**Estado.** Congelada (v1), 2026-12-16.

# Piezas — Tokenizador BPE

1. **Suite de pruebas y datos.** Primero se escriben los tests de todo lo que prometimos,
   marcados como «pendiente», y el script que baja TinyStories. Así, antes de escribir el
   código, ya está claro qué significa que funcione.
2. **Entrenamiento BPE.** Cortar el texto en palabras, separar `<|endoftext|>` y aprender
   las fusiones (versión de libro y versión rápida). Terminada cuando el ejemplo a mano y
   la comparación entre versiones pasan a verde.
3. **Codificar, decodificar, guardar y comandos.** Usar la tabla para ir de texto a
   números y de vuelta, guardarla en formato GPT-2 y los comandos `train`, `encode` y
   `decode`. Terminada cuando no queda ningún test pendiente y TinyStories entrena dentro
   de los límites.

En serie: cada pieza usa la anterior. Todo lo de la especificación tiene su pieza.
Fuera: los 2 GB en streaming y el multiproceso (fase 3), tokenizador de dominio (fase 5).

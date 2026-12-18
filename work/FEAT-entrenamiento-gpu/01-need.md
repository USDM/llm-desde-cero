# Need — Primer entrenamiento real en GPU alquilada

**Problema.** El modelo actual (3,4 M parámetros, 15 min de CPU, solo el archivo pequeño) pierde el
hilo, no copia «Zuzanna» la segunda vez y tiene perplejidad 23,6. El código solo corre en CPU.

**Para quién.** Uriel (página visual por PR; paga la GPU). Lo usan después las fases 5 y 6.

**Entra.** Código en GPU (bfloat16) sin cambiar fórmulas; TinyStories completo; prueba de humo;
barrido de learning rate y lote; mini ley de escala; modelo final ~20 M comparado con el actual;
guía para alquilar y apagar; páginas, recorridos y fichas.

**Fuera.** Datos nuevos (fase 5), instrucciones (fase 6), varias GPUs y kernels (fase 7), modelos enormes.

**Éxito.** ≤ 25 USD; gráficas del barrido y de la ley de escala; modelo final con clara menor
perplejidad y mejor examen en la misma validación, cuentos más coherentes, y «Zuzanna» copiada (o
explicado por qué no); todo usable en la CPU de casa.

**Decidido.** Fase completa: barrido + ley de escala (4 tamaños) + modelo final ~20 M (Q-ambicion = A). RunPod o Lambda, RTX 4090 / L4, ≤ 25 USD.

**Estado.** Congelada (v1), 2026-12-18.

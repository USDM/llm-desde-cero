# Module Spec — Primer entrenamiento real en GPU

Modalidad automático + ahorro · Camino A (sin IA de producto) · Rigor 1, con tope de gasto.

## A.1 — Qué ves y haces
- **Entrenar en GPU o CPU con el mismo comando.** `llm.train` elige la GPU si hay y usa bf16 en ella. El tamaño del modelo se elige con flags (`--d-model`, `--layers`, `--heads`, `--d-ff`, `--context`).
- **Datos completos.** Un script baja el fichero de entrenamiento entero (~2,2 GB) y `llm.data prepare` lo tokeniza en paralelo, copiando la validación de siempre.
- **Prueba de humo de 2 minutos** nada más alquilar: dice «puedes lanzar» o qué falla.
- **Barrido y ley de escala** con un script. `llm.compare` hace la tabla de todos los entrenamientos.
- **Todo se usa en casa:** los checkpoints de la GPU funcionan en tu CPU, y `llm.evaluate --window 128` compara modelos de distinto contexto.
- **Guía paso a paso** que termina en **apagar la máquina**.

Reglas:
- **Las fórmulas no cambian.** Solo cambian dónde se calcula y con qué precisión.
- **En CPU, todo da exactamente los mismos números** que hoy.
- **bf16 solo en las multiplicaciones.** Los pesos, AdamW, RMSNorm y la pérdida siguen en 32 bits.
- **Comparación justa:** todos los modelos se miden con la misma validación (que ninguno usó para aprender) y con ventanas de 128.
- **Mismo tokenizador** en todos los modelos.
- **Cada entrenamiento tiene un tope de minutos.** El gasto total máximo es de 25 USD.

Errores claros:
- `--device cuda` sin GPU;
- bf16 en una GPU que no lo soporta;
- un fichero de validación que no existe.

## A.3 — Lo que dice el código hoy
- **Ya está bien:**
  - RoPE viaja con el modelo;
  - la máscara y la caché nacen donde está su entrada;
  - AdamW crea sus memorias junto a cada peso.
- **Hay que cambiar:**
  - `train.py` no mueve nada y siempre usa el tamaño por defecto;
  - el recorte hace unas 30 esperas por paso;
  - los checkpoints se cargan sin `map_location`;
  - la evaluación y la generación crean sus tensores en la CPU.
- **Datos:** prepararlos en un solo núcleo tardaría ~8 min; en paralelo, 1–2 min. Son ~540 M tokens, ~1,1 GB.
- **Coste estimado:** la ley de escala más el barrido son menos de 3 h de GPU, unos 2–3 USD, muy por debajo del tope.

## A.4 — Diseño
- **Un solo sitio decide el dispositivo y la precisión** (`src/llm/device.py`).
- El modelo se mueve a la GPU **antes** de crear AdamW.
- `autocast` en bf16 envuelve el modelo, y la pérdida se calcula sobre puntuaciones pasadas a 32 bits.
- El recorte se hace sin esperas: misma cuenta, aplicada con `clamp`.
- **Modelos nuevos con contexto 256**, comparados con ventanas de 128.
- **Ley de escala con 4 tamaños**, unos 20 tokens por parámetro y el learning rate del barrido:
  - XS, ≈ 1,4 M;
  - S, ≈ 3,4 M (el actual);
  - M, ≈ 10 M;
  - L, ≈ 18 M (el final).
- **Barrido sobre el tamaño S:** learning rate 3e-4, 1e-3, 3e-3 y 1e-2; lote 32, 64 y 128.
- Los resultados pequeños de cada entrenamiento (`run.json`, métricas y evaluación) van al repo en `resultados/`. Los `.pt` no.

## A.5 — Límites
- Gasto ≤ 25 USD.
- El modelo L entrena a ≥ 100.000 tokens/s en una RTX 4090.
- Preparar los datos tarda ≤ 15 min.
- Los tests tardan ≤ 90 s.

## A.6 — Cómo sabremos que está hecho
**En la CPU, automático:**
- mismas pérdidas que hoy;
- el recorte nuevo da lo mismo que el viejo;
- bf16 en CPU se queda a menos de 0,05 de fp32;
- los checkpoints se cargan en otro dispositivo;
- los flags de tamaño crean el modelo pedido;
- prepararlos en paralelo da lo mismo que en un solo núcleo;
- `--window` funciona;
- los errores son claros;
- el vigilante sigue en verde.

**En la GPU, a mano:**
- la prueba de humo pasa;
- gráficas del barrido y de la ley de escala;
- el modelo L frente a `runs/tiny` en la misma validación;
- el texto de Zuzanna con el modelo L;
- el gasto apuntado.

## A.7 — Red-team (rápido)
1. **Olvidar apagar la máquina.** Lo cubren la guía, el tope de minutos y el tiempo impreso.
2. **La GPU no da números idénticos a la CPU.** Se compara con tolerancia.
3. **Cuentos repetidos entre el fichero de entrenamiento y el de validación.** Pueden dar una perplejidad algo optimista: queda como riesgo con nombre, para la fase 5.
4. **Una GPU sin bf16.** Lo avisa un error al empezar.
5. **Perder resultados al apagar.** Se descargan antes, y los scripts copian las métricas a `resultados/`.

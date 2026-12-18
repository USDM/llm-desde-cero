"""Parte V (escalar y lo pendiente), Parte VI (metodología) y apéndices."""

import unicodedata

from componentes import codigo, codigo_libre, e, figura, frase, nf, pc, recuadro, tabla


def fase3(d, f):
    G, H, DF = d["gpu"], d["herramientas"], d["datos_full"]
    R = G["redondeo"]
    return "Hacerlo más grande: la fase 3 en GPU", f"""
<p class="entradilla">El modelo de este libro se entrenó 15 minutos en un ordenador normal. Para que copie nombres, no
pierda el hilo y escriba mejor hace falta más: más datos, más parámetros y una tarjeta gráfica (GPU). Todo el código para
hacerlo está escrito, probado y ensayado; falta alquilar la máquina.</p>
{frase("Un solo sitio elige la GPU si hay y, en ella, bfloat16; las multiplicaciones van en 16 bits, los pesos y la pérdida en 32; con 541,6 millones de piezas de cuentos, un barrido de 12 entrenamientos elige el mejor learning rate y lote, y una ley de escala con 4 tamaños (de 1,4 a 18,3 millones de parámetros) muestra cuánto mejora al crecer; la estimación es de unas 2,5 horas de GPU y unos 2 dólares.")}
<h2>Por qué una GPU</h2>
<p>Un procesador normal (CPU) tiene pocos núcleos muy listos. Una tarjeta gráfica tiene <b>miles</b> de núcleos sencillos que
hacen la misma cuenta a la vez, y multiplicar matrices —el 95 % del trabajo del modelo— es justo eso. Nuestro entrenamiento iba
a unas 4.000 piezas por segundo en la CPU; a una GPU de alquiler le pedimos al menos 100.000 con el modelo más grande.</p>
<h2>Qué cambió en el código (y qué no)</h2>
<p>Ninguna fórmula. La GPU tiene su propia memoria y solo calcula con lo que está en ella, así que el modelo se mueve allí una
vez (<span class="mono">.to(device)</span>), y cada lote en cada paso. AdamW se crea <b>después</b> de mover el modelo, para que sus
memorias nazcan junto a cada peso. El recorte ya no le pregunta a la GPU 30 veces por paso (cada pregunta obliga a esperar).
Los checkpoints se leen en la CPU para usarlos en casa. Y lo más importante: en la CPU, 10 pasos de prueba dan
<b>exactamente</b> las mismas pérdidas que antes del cambio, cifra a cifra.</p>
{codigo("src/llm/device.py", "pick_precision", ["«auto» elige bfloat16 en una GPU que lo soporte y float32 en la CPU; pedir bf16 en una GPU que no lo tiene da un error claro."])}
<h2>bfloat16: media precisión</h2>
<p>Un número decimal se guarda en tres partes: signo, exponente (el tamaño) y mantisa (las cifras). float32 usa 32 bits (23 de
mantisa, ≈ 7 cifras); <b>bfloat16</b> usa 16 (7 de mantisa, ≈ 3 cifras) pero con el mismo exponente, así que nunca se desborda.
Las GPUs modernas multiplican en 16 bits varias veces más rápido. Por ejemplo, los pesos de W<sub>Q</sub> del modelo:</p>
{tabla(["float32", "bfloat16"], [[f"{a:.7f}", f"{b:.7f}"] for a, b in R["ejemplos"][:4]], numericas=(0, 1))}
<p>Error medio {nf(R["error_medio"], 3)} %. Solo las multiplicaciones van en 16 bits; los pesos guardados, AdamW, RMSNorm y la
pérdida siguen en 32. En la CPU de casa el resultado de 10 pasos en bf16 se quedó a {G["perdidas"]["max_diferencia_bf16"]:.4f} del de 32 bits:</p>
{figura(f["bf16"], "Diez pasos de entrenamiento en 32 bits (idénticos a antes de la fase 3) y en bfloat16.")}
<h2>Todos los cuentos</h2>
<p>El fichero completo de TinyStories tiene {nf(DF["bytes"])} bytes y {nf(DF["cuentos"])} cuentos. Cargarlo entero como texto ocuparía
más de {nf(DF["str_gb_unicode"], 1)} GB (la primera versión se quedó sin memoria), así que se corta en 32 trozos que acaban justo tras un fin de
cuento y 4 procesos leen cada uno el suyo del disco. Resultado: <b>{nf(DF["tokens"])}</b> piezas en {DF["medido"]["segundos"]} s,
idénticas a tokenizarlo de una vez. La validación sigue siendo la de siempre, para comparar con justicia.</p>
<h2>El barrido y la ley de escala</h2>
<p>El <b>learning rate</b> es el ajuste que más cambia un entrenamiento. En vez de adivinarlo, se prueban 4 valores × 3 tamaños de
lote (12 entrenamientos cortos de 20 millones de piezas con el tamaño S) y se elige el de menor pérdida de validación. Con eso se
entrenan 4 tamaños, cada uno con unas 20 piezas por parámetro (la regla de <b>Chinchilla</b>):</p>
{tabla(["tamaño", "parámetros", "piezas de texto", "minutos estimados"], [[s["nombre"], nf(s["parametros"]), nf(s["tokens"]), nf(s["minutos"], 1)] for s in H["escala"]], numericas=(1, 2, 3))}
{figura(f["escala"], "En los modelos pequeños casi todo son las tablas de palabras; al crecer, dominan los bloques.")}
<p>El coste se estima con una fórmula que usan también los grandes laboratorios: entrenar cuesta ≈ <b>6 × parámetros × piezas</b>
operaciones (2 hacia delante y 4 hacia atrás). Para el modelo L: 6 × 18,3 M × 366 M ≈ 4·10<sup>16</sup>. A 100.000 piezas por segundo son
unos 61 minutos. Todo el plan: unos <b>{nf(H["minutos_total"], 0)} minutos ≈ {nf(H["usd_total"], 2)} USD</b> a 0,70 USD la hora.</p>
<h2>La sesión, paso a paso</h2>
{tabla(["paso", "qué hace"], [
    ["Ensayar en casa", "prueba_humo.sh y barrido.sh en CPU con modelos diminutos: funciona de punta a punta"],
    ["Alquilar", "RunPod con 10 USD de crédito prepago (tope duro), RTX 4090, plantilla PyTorch"],
    ["preparar_maquina.sh", "torch con CUDA, descargar y preparar los 541,6 M de piezas"],
    ["prueba_humo.sh", "20 pasos GPU vs CPU (diferencia &lt; 0,05) y velocidad real; solo sigue si dice «OK»"],
    ["barrido.sh todo", "12 entrenamientos del barrido + XS, S, M y L"],
    ["Descargar y comprobar", "resultados/ y el modelo L; generar y evaluar en casa"],
    ["APAGAR", "Terminate (no solo Stop) y apuntar el gasto"],
])}
"""


def pendiente(d, f):
    return "Lo que queda: de escribir cuentos a conversar", f"""
<p class="entradilla">El modelo de este libro continúa textos. Si le escribes una pregunta, sigue escribiendo como si fuera un
cuento. Convertirlo en un asistente que contesta es otro paso, y es el que queda por recorrer.</p>
{recuadro("Dónde estamos", """<p>Las fases 1 (tokenizador), 2 (Transformer y entrenamiento) y 4 (caché, filtros y evaluación) están
<b>terminadas y certificadas</b>; la fase 4 se hizo antes que la 3 porque no necesitaba GPU. De la fase 3 está todo el código
preparado y ensayado; falta la sesión de GPU. Quedan las fases 5 (datos) y 6 (convertirlo en un chat).</p>""", "idea")}
<h2>Fase 3: ejecutar la sesión de GPU</h2>
<p>Es seguir la guía del capítulo anterior. Lo que esperamos ver: la pérdida baja al crecer el modelo siguiendo una curva suave
(la ley de escala); el modelo L escribe cuentos más coherentes, y quizá aprende a <b>copiar</b> el nombre «Zuzanna» la segunda vez.
Ese truco —una cabeza marca «qué venía después de ␣Z» y otra, en un bloque posterior, lo busca y lo copia— se llama <b>cabeza de
inducción</b> y aparece en los modelos cuando tienen tamaño y datos suficientes.</p>
<h2>Fase 5: mejores datos</h2>
<p>Un modelo es tan bueno como lo que lee. TinyStories tiene cuentos casi repetidos (incluso entre el fichero de entrenamiento y el
de validación, lo que hace la perplejidad algo optimista). La fase 5 enseña a <b>filtrar</b> (quitar textos de mala calidad),
<b>deduplicar</b> (quitar repetidos, también los casi iguales) y <b>mezclar</b> fuentes (por ejemplo, un trozo de textos reales de
la web), y quizá pasar a español con un tokenizador entrenado en español.</p>
<h2>Fase 6: convertirlo en un chat</h2>
<p>Un modelo como el nuestro se llama <b>modelo base</b>: sabe continuar textos. Un asistente es ese mismo modelo, después de un
segundo entrenamiento más corto, el <b>post-training</b>. Tiene dos partes.</p>
<h3>1. Ajuste por instrucciones (SFT)</h3>
<p>Se reúnen miles de conversaciones de ejemplo, cada una con una petición y una buena respuesta, y se escriben con un formato fijo
que el modelo aprende a reconocer, con marcas especiales nuevas en el vocabulario (como hicimos con «fin de cuento»):</p>
{codigo_libre("Una conversación de entrenamiento (formato de ejemplo)", '''<|usuario|>Escribe un cuento corto sobre un perro que tiene miedo de la lluvia.<|fin|>
<|asistente|>Había una vez un perro llamado Max que temblaba cada vez que llovía...<|fin|>''', [
    "Se sigue entrenando con la misma pérdida de siempre (−ln p de la palabra siguiente), con un learning rate más bajo.",
    "La diferencia clave: la pérdida solo se cuenta en las piezas de la <b>respuesta</b>. Las de la pregunta se leen pero no se castigan (se «enmascaran»), porque no queremos que aprenda a escribir preguntas sino a contestarlas.",
    "Al usarlo, el programa de chat escribe la pregunta del usuario con ese formato, añade «&lt;|asistente|&gt;» y deja que el modelo genere hasta «&lt;|fin|&gt;». Exactamente nuestro <code>generate</code>, con la marca de fin como parada.",
])}
<p>Con nuestro modelo de cuentos, el primer chat posible sería modesto: «escríbeme un cuento sobre X» y que lo haga. Para preguntas
de verdad haría falta un modelo base más grande, entrenado con textos variados (fase 5).</p>
<h3>2. Aprender de recompensas (GRPO y parecidos)</h3>
<p>El SFT imita ejemplos. El siguiente paso es que el modelo mejore probando: escribe varias respuestas a la misma pregunta, una
<b>recompensa</b> puntúa cada una y el entrenamiento sube la probabilidad de las mejores y baja la de las peores. Con
<b>recompensas verificables</b> (por ejemplo, problemas de matemáticas cuya solución se puede comprobar, o «el cuento tiene que
mencionar al perro y acabar bien»), no hace falta que una persona puntúe cada respuesta. GRPO es una forma de hacerlo que compara
cada respuesta con la media de su grupo. Otras familias de métodos (RLHF, DPO) usan preferencias de personas entre dos respuestas.</p>
<h2>Fase 7 (opcional): más rápido y más grande</h2>
<p>Escribir piezas de GPU a medida (kernels, por ejemplo con Triton o FlashAttention para la atención), repartir el entrenamiento
entre varias GPUs, mezclas de expertos (bloques que solo se activan para ciertas piezas) o modelos que también leen imágenes.</p>
"""


def metodologia(d, f):
    prs = [
        ["1", "Tokenizador BPE", "#6–#8", "certificada"], ["2", "Transformer: capas, atención, modelo, pérdida, AdamW, entrenar, generar", "#18–#24", "certificada"],
        ["4", "KV cache, top-k/top-p, perplejidad y examen", "#31–#34", "certificada (#35)"], ["—", "Páginas «Cómo se conecta todo» y recorrido global", "#36–#37", "hecho"],
        ["3", "GPU: promesas, dispositivo y bf16, datos completos, herramientas", "#45–#48", "código listo; falta la sesión de GPU"],
    ]
    return "Cómo lo hicimos: la metodología", f"""
<p class="entradilla">Construir un modelo de lenguaje desde cero tiene muchas piezas y es fácil equivocarse en silencio: un
número mal y el modelo «aprende» igual, solo que peor. Por eso trabajamos con un método que obliga a decir qué se promete,
comprobarlo y explicarlo, pieza a pieza.</p>
{frase("Cada fase empieza escribiendo qué problema resuelve y cómo sabremos que salió bien (necesidad), se especifica y se planea en PRs pequeños que firma una persona; en cada PR primero se escriben las promesas como tests, después el código, y se acompaña de una página visual, un recorrido con datos reales y fichas que anclan cada decisión al código; al final, una certificación dice qué se cumplió y qué riesgos se aceptan.")}
<h2>Los pasos de cada fase</h2>
{tabla(["paso", "qué se decide", "quién firma"], [
    ["Necesidad", "el problema, para quién, qué entra y qué no, cómo sabremos que salió bien", "Uriel"],
    ["Especificación", "comportamiento, reglas, errores, diseño, límites medibles, criterios de aceptación, riesgos", "Uriel"],
    ["Plan", "las piezas y los PRs, en orden; cada uno con su issue en GitHub", "Uriel"],
    ["Construir", "un PR por pieza: tests primero, código, página visual, recorrido, fichas", "Uriel revisa y hace merge"],
    ["Validar y entregar", "suite en verde, criterios comprobados, riesgos con nombre; certificación", "Uriel firma"],
])}
<h2>Las promesas primero</h2>
<p>El primer PR de cada fase no construye nada: escribe todas las promesas de la especificación como <b>tests que fallan a
propósito</b> (marcados como «pendientes» de forma estricta: si uno empieza a pasar sin quitarle la marca, la suite se pone en rojo).
En cada PR siguiente, al construir la pieza, sus promesas pasan a verde. Así la meta no se mueve para acomodarse a lo que salió.
Hoy el proyecto tiene 105 tests y ninguno pendiente.</p>
<h2>El vigilante de atajos</h2>
<p>El objetivo era aprender construyendo cada pieza. Un test lee el código del modelo, el entrenamiento y la evaluación con el
analizador de Python y falla si aparece cualquier pieza ya hecha de PyTorch (<span class="mono">nn.Linear</span>,
<span class="mono">torch.optim</span>, <span class="mono">F.softmax</span>…). El vigilante también se vigila: otro test comprueba que
detecta un fichero con trampas.</p>
<h2>Fichas, fábricas y páginas visuales</h2>
<p>Cada pieza del sistema tiene una <b>ficha</b>: qué hace, qué reglas sigue y por qué, con cada decisión <b>anclada</b> a una línea
concreta del código mediante una huella. Si el código cambia, el validador de fichas avisa y obliga a revisar la ficha y volver a
sellarla. Cada PR tiene además una <b>fábrica</b> (un script que pasa una entrada real por las funciones del código e imprime cada
paso) y una <b>página visual</b> con el formato que has visto en este libro: en una frase, diccionario con dibujos, bloques con qué es,
por qué, para qué y cómo, y «Cómo se conecta todo» con fórmulas y números reales. Este libro reúne esas páginas.</p>
<h2>El recorrido del proyecto</h2>
{tabla(["fase", "qué", "PRs", "estado"], prs)}
{recuadro("Lo que aprendimos del método", """<p>Varias veces el método pilló errores que habrían pasado: un esqueleto que tocaba código ya
anclado (lo detectó el validador de fichas), una validación que habría sido injusta con el modelo anterior (la detectó la
especificación), una caché que copiaba demasiado y casi no aceleraba (la detectó la medida), y una preparación de datos que se quedaba
sin memoria (la detectó el ensayo). Cada vez quedó escrito en las actas, con la decisión que se tomó.</p>""", "idea")}
"""


def comandos(d, f):
    return "Apéndice A — Comandos", f"""
<p>Todo se ejecuta desde la carpeta del proyecto con <span class="mono">uv</span>, que instala Python y las dependencias.</p>
{codigo_libre("Instalar y comprobar", '''uv sync                     # instala las dependencias (torch para CPU, einops, numpy, regex, pytest)
uv run pytest               # 105 tests
node validar-fichas.mjs     # comprueba que las fichas siguen ancladas al código''')}
{codigo_libre("Fase 1: tokenizador", '''./scripts/descargar_tinystories.sh
uv run python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt --vocab-size 10000 --out tokenizers/tinystories-10k
uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Once upon a time"
uv run python -m llm.tokenizer decode --tokenizer tokenizers/tinystories-10k 427 437 259 396''')}
{codigo_libre("Fase 2: datos, entrenar y generar", '''uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid
uv run python -m llm.train --data data/tinystories-valid --out runs/tiny --max-minutes 15
uv run python -m llm.train --out runs/tiny --resume
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" [--step 0] [--temperature 0.8] [--seed 7]''')}
{codigo_libre("Fase 4: filtros, caché y evaluación", '''uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --top-k 40 --top-p 0.9 --timing [--no-cache]
uv run python -m llm.evaluate --run runs/tiny [--window 128]''')}
{codigo_libre("Fase 3: GPU", '''./scripts/descargar_tinystories.sh --train
uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k --input data/TinyStoriesV2-GPT4-train.txt \\
    --out data/tinystories-full --validation-from data/tinystories-valid/val.npy --workers 4
DEVICE=cpu bash scripts/gpu/prueba_humo.sh                 # ensayo en casa
ENSAYO=1 DEVICE=cpu bash scripts/gpu/barrido.sh todo       # ensayo en casa
bash scripts/gpu/preparar_maquina.sh && bash scripts/gpu/prueba_humo.sh && bash scripts/gpu/barrido.sh todo   # en la GPU
uv run python -m llm.compare --runs runs/escala-* --out resultados/escala.json''')}
{codigo_libre("Páginas visuales y este libro", '''uv run python scripts/visual_global.py            # docs/visual/global.html (y una por PR)
uv run python scripts/libro/recoger_datos.py       # los números reales del libro
uv run --with matplotlib --with pypdf python scripts/libro/construir.py   # docs/libro/llm-desde-cero.pdf''')}
"""


def mapa(d, f):
    filas = [
        ["Tokenizador", "src/llm/tokenizer/bpe.py, tokenizer.py, gpt2_format.py", "train_bpe, learn_merges, pretokenize, Tokenizer.encode/decode, apply_merges"],
        ["Datos", "src/llm/training/data.py, src/llm/data.py", "prepare_token_files, encode_file_in_parallel, load_tokens, get_batch"],
        ["Capas", "src/llm/model/layers.py", "Linear, Embedding, RMSNorm, softmax, silu, SwiGLU"],
        ["Atención", "src/llm/model/attention.py", "RotaryPositionalEmbedding, scaled_dot_product_attention, causal_mask, MultiHeadSelfAttention, KVCache"],
        ["Modelo", "src/llm/model/transformer.py", "ModelConfig, TransformerBlock, TransformerLM, GenerationCache, count_parameters"],
        ["Pérdida y optimización", "src/llm/training/loss.py, optimizer.py", "cross_entropy, AdamW, cosine_learning_rate, clip_gradient_norm"],
        ["Entrenar", "src/llm/training/loop.py, checkpoint.py, src/llm/train.py", "train_one_step, estimate_validation_loss, save/load_checkpoint, run_training"],
        ["Generar", "src/llm/model/generation.py, src/llm/generate.py", "filter_logits, choose_next_token, generate, generate_with_cache"],
        ["Evaluar", "src/llm/evaluation.py, src/llm/evaluate.py", "perplexity, build_cloze_exam, score_cloze_exam"],
        ["GPU y comparar", "src/llm/device.py, src/llm/compare.py, scripts/gpu/", "pick_device, pick_precision, autocast, summarize_run"],
        ["Pruebas", "tests/", "test_t2…t7 (fase 2), test_f4_inferencia, test_f3_gpu, test_sin_atajos"],
        ["Documentación", "docs/sistema, docs/visual, docs/recorridos, docs/gpu", "fichas, páginas visuales, recorridos, guía de la GPU"],
    ]
    return "Apéndice B — Mapa del código", f"""<p>Dónde vive cada pieza del libro en el repositorio.</p>{tabla(["pieza", "archivos", "funciones principales"], filas)}"""


GLOSARIO = [
    ("AdamW", "Regla para corregir los pesos usando la media de sus gradientes (dirección) y la de sus cuadrados (tamaño típico), y encogiendo un poco cada peso."),
    ("Atajo residual", "Sumar la corrección de una pieza al vector, en vez de reemplazarlo. Así nada de lo anterior se pierde."),
    ("Atención", "La pieza donde cada palabra compara su consulta con las claves de ella misma y de las anteriores y se lleva una mezcla de sus valores."),
    ("autocast", "Modo de PyTorch en el que las multiplicaciones se hacen en 16 bits y el resto se queda en 32."),
    ("Barrido", "Entrenar varias veces cambiando solo uno o dos ajustes para ver cuál funciona mejor."),
    ("bfloat16 (bf16)", "Forma de guardar números con 16 bits: menos cifras que float32 pero el mismo rango. Más rápida en GPU."),
    ("Bloque", "RMSNorm → atención → sumar → RMSNorm → SwiGLU → sumar. El modelo apila 4."),
    ("BPE", "Byte pair encoding: aprender a fusionar las parejas de piezas más frecuentes para formar el vocabulario."),
    ("Byte", "Número del 0 al 255. Cualquier texto se guarda como una lista de bytes."),
    ("Cabeza", "Una de las búsquedas de atención en paralelo; cada una trabaja con un trozo del vector."),
    ("Cabeza de inducción", "Truco de atención en dos pasos que permite copiar lo que vino después de algo la otra vez que apareció."),
    ("Calentamiento", "Primeros pasos del entrenamiento con el learning rate subiendo poco a poco."),
    ("Checkpoint", "Foto guardada del entrenamiento: pesos, memoria de AdamW, paso, configuración y estado del azar."),
    ("Chinchilla (regla)", "Para un presupuesto de cálculo, crecer modelo y datos a la par: unas 20 piezas de texto por parámetro."),
    ("Clave (K)", "Vector que dice «cómo me encuentran» las demás palabras en la atención."),
    ("Consulta (Q)", "Vector que dice «qué busco» en la atención."),
    ("Contexto (ventana)", "Cuántas piezas puede leer el modelo de una vez (128 en el nuestro)."),
    ("CPU / GPU", "El procesador normal (pocos núcleos listos) y la tarjeta gráfica (miles de núcleos sencillos que hacen la misma cuenta a la vez)."),
    ("Cross entropy (pérdida)", "−ln del porcentaje que el modelo dio a la palabra correcta; su media es lo que el entrenamiento baja."),
    ("CUDA", "El sistema de NVIDIA para programar sus GPUs; PyTorch llama «cuda» a la GPU."),
    ("Datos de validación", "Textos que nunca se usan para aprender, solo para medir."),
    ("Decodificar", "Convertir números en texto juntando los bytes de cada pieza."),
    ("Device", "Dónde vive un tensor y dónde se calcula: «cpu» o «cuda»."),
    ("d_model", "Cuántos números tiene el vector de cada pieza (128)."),
    ("Embedding", "Tabla con un vector por pieza del vocabulario; convertir un id en vector es leer su fila."),
    ("Entrenar", "Ajustar los pesos repitiendo: lote, pérdida, gradientes, corrección."),
    ("Examen de completar", "100 palabras tapadas en cuentos de validación; se mira si el modelo las acierta."),
    ("Fábrica", "Script del proyecto que pasa una entrada real por las funciones del código e imprime cada paso."),
    ("Ficha", "Documento de una pieza del sistema con sus reglas y decisiones ancladas a líneas del código."),
    ("FLOP", "Una suma o multiplicación. Entrenar cuesta unos 6 × parámetros × piezas."),
    ("Fusión (merge)", "Regla aprendida del tokenizador: estas dos piezas juntas forman una nueva."),
    ("Generar", "Escribir eligiendo palabra a palabra con los porcentajes del modelo."),
    ("Gradiente", "Para cada peso, cuánto cambiaría la pérdida si el peso subiera un poquito."),
    ("GRPO", "Forma de aprender de recompensas comparando varias respuestas a la misma pregunta con la media de su grupo."),
    ("id", "Número fijo de cada pieza del vocabulario."),
    ("KV cache", "Memoria de las claves y valores de las palabras ya leídas para no recalcularlas al generar."),
    ("Learning rate", "Tamaño del paso con el que se corrigen los pesos."),
    ("Ley de escala", "Cómo baja la pérdida al hacer el modelo (y los datos) más grandes."),
    ("Linear", "Capa que multiplica el vector por una matriz de pesos."),
    ("Logit (puntuación)", "Número que el modelo da a cada palabra posible antes de convertirlo en porcentaje."),
    ("Lote", "Grupo de trozos de texto que se procesan juntos en un paso (32 de 128 piezas)."),
    ("Máscara causal", "Regla que impide a cada palabra mirar las posteriores."),
    ("Modelo base", "Modelo que solo continúa textos, antes del post-training."),
    ("Parámetro (peso)", "Cada número que el modelo aprende (3.413.120 en el nuestro)."),
    ("Perplejidad", "e elevado a la pérdida media: «entre cuántas palabras duda el modelo»."),
    ("Post-training", "Entrenamiento posterior (SFT, recompensas) que convierte un modelo base en un asistente."),
    ("Pretoken", "Trozo de texto (una palabra con su espacio, o un signo) en que se corta el texto antes de aplicar las fusiones."),
    ("Prueba de humo", "Ensayo corto nada más alquilar la GPU, para que lo que vaya a fallar falle antes de gastar."),
    ("Recorte (clip)", "Encoger todos los gradientes si su tamaño total pasa de un límite."),
    ("RMSNorm", "Dividir el vector por la raíz de la media de sus cuadrados para que tenga tamaño típico 1."),
    ("RoPE", "Girar consultas y claves según la posición para que la atención sepa la distancia entre palabras."),
    ("SFT", "Ajuste por instrucciones: seguir entrenando con conversaciones de ejemplo, contando la pérdida solo en las respuestas."),
    ("SiLU", "z / (1 + e<sup>−z</sup>): deja pasar los positivos y apaga suavemente los negativos."),
    ("softmax", "Convierte puntuaciones en porcentajes que suman 100 %."),
    ("SwiGLU", "Taller de cada palabra: agranda el vector, una rama con SiLU por una compuerta, y lo devuelve a su tamaño."),
    ("Temperatura", "Número por el que se dividen las puntuaciones antes de softmax: bajo = seguro, alto = arriesgado."),
    ("Tensor", "Tabla de números de cualquier número de dimensiones (un vector, una matriz, un lote de matrices…)."),
    ("Test", "Comprobación automática de que el código cumple una promesa."),
    ("Token (pieza)", "Trozo de texto que el modelo trata como una unidad."),
    ("Tokenizador", "Programa que parte el texto en piezas y les da números (y al revés)."),
    ("top-k / top-p", "Filtros que, antes de elegir, dejan solo las k mejores palabras o las mejores hasta sumar p."),
    ("Transformer", "La arquitectura del modelo: Embedding, bloques de atención + SwiGLU con atajos, capa de salida."),
    ("Valor (V)", "Vector que una palabra «entrega» a las que la miran en la atención."),
    ("Vector", "Lista de números; se puede imaginar como una flecha en un espacio de muchas dimensiones."),
    ("Vocabulario", "Todas las piezas que conoce el tokenizador (10.000)."),
]


def glosario(d, f):
    items = "".join(f"<dt>{t}</dt><dd>{x}</dd>" for t, x in sorted(GLOSARIO, key=lambda kv: unicodedata.normalize("NFD", kv[0].lower()).encode("ascii", "ignore")))
    return "Glosario", f'<dl class="glosario cols2">{items}</dl>'

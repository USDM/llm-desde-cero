"""Parte III: aprender (pérdida, gradiente y AdamW, el entrenamiento)."""

import math

from componentes import cadena, codigo, codigo_libre, e, figura, frase, nf, pc, recuadro, tabla, vis


def perdida(d, f):
    g, o = d["global"], d["optimizacion"]
    P = g["modelo"]["posiciones"][:-1]
    ejemplos = [P[1], P[6], P[4], P[7]]
    filas = [[f"«{e(vis(p['token']))}»", f"«{e(vis(p['siguiente']))}»", pc(p["p"], 3), nf(p["perdida"], 3), nf(p["puesto"])] for p in ejemplos]
    zset = {i + k for i, t in enumerate(g["tokens"]) if t == " Z" for k in range(4)}
    zl = [p["perdida"] for i, p in enumerate(P) if i + 1 in zset]
    resto = [p["perdida"] for i, p in enumerate(P) if i + 1 not in zset]
    return "La pérdida: un número para el error", f"""
<p class="entradilla">Para aprender hay que saber cuánto se equivoca uno. La <b>pérdida</b> convierte «el modelo le dio
poco porcentaje a la palabra correcta» en un número que se puede bajar.</p>
{frase("En cada posición, el modelo da un porcentaje p a la palabra que de verdad venía; la pérdida de esa posición es −ln p (0 si le dio el 100 %, enorme si le dio casi nada), y la pérdida del texto es la media de todas las posiciones.")}
<h2>La fórmula y por qué castiga así</h2>
<p>La pérdida (<i>cross entropy</i>, entropía cruzada) de una posición es ℓ = −ln <i>p</i>(correcta). El logaritmo hace que
acertar con seguridad cueste casi nada y que fallar con seguridad cueste muchísimo:</p>
{tabla(["porcentaje a la correcta", "pérdida −ln p"], [["100 %", "0"], ["87 %", nf(-math.log(0.87), 3)], ["50 %", nf(-math.log(0.5), 3)], ["1 %", nf(-math.log(0.01), 3)], ["0,01 % (1 entre 10.000)", nf(-math.log(0.0001), 3)], ["0,0001 %", nf(-math.log(0.000001), 3)]], numericas=(1,))}
{recuadro("¿Cómo sabe la fórmula cuál es la correcta?", """<p>No lo sabe ella: se lo decimos nosotros. En el entrenamiento cada
posición tiene su respuesta (la palabra que de verdad venía en el cuento). La fórmula solo mira el porcentaje que el modelo le dio
<b>a esa</b>. Como los porcentajes suman 100 %, subir el de la correcta obliga a bajar los demás: castigar la correcta
basta.</p>""", "idea")}
<p>Un modelo recién nacido reparte casi igual entre las 10.000 palabras: a la correcta le da ≈ 1/10.000 y su pérdida es
ln 10.000 = {nf(d["ln10000"], 4)}. Lo comprobamos: el modelo sin entrenar dio una pérdida de {nf(o["perdida_inicial"], 4)}.</p>
<h2>La pérdida del texto de ejemplo, palabra a palabra</h2>
<p>El modelo entrenado leyendo el texto de Zuzanna (en «puesto», la posición de la correcta entre las 10.000):</p>
{tabla(["tras", "venía", "le dio", "pérdida", "puesto"], filas, numericas=(2, 3, 4))}
{figura(f["perdidas"], "Verde: menos de 1 (acertó). Amarillo: de 1 a 5. Naranja: más de 5. Los picos son las piezas de «Zuzanna».")}
<p>La media de las {len(P)} posiciones es <b>{nf(g["modelo"]["perdida_media"], 4)}</b>. Casi toda la culpa es del nombre raro: sus 8
piezas tienen pérdidas entre {nf(min(zl), 1)} y {nf(max(zl), 1)}; sin ellas, la media sería {nf(sum(resto) / len(resto), 2)}. Y el
modelo no aprende a copiar el nombre la segunda vez: lo falla igual que la primera.</p>
<h2>Perplejidad: la pérdida que se entiende</h2>
<p>Una pérdida de 3,16 no se imagina. Su exponencial sí: e<sup>pérdida</sup> es la <b>perplejidad</b>, que se lee como «el modelo
duda como si eligiera al azar entre N palabras». El modelo recién nacido: e<sup>9,22</sup> ≈ 10.100 (todo el vocabulario). El
entrenado, con cuentos normales: e<sup>3,16</sup> ≈ 23,6. Con el texto de Zuzanna: e<sup>{nf(g["modelo"]["perdida_media"], 2)}</sup> ≈
{nf(g["modelo"]["perplejidad"], 0)}.</p>
{codigo("src/llm/training/loss.py", "cross_entropy", [
    "En vez de calcular softmax y luego el logaritmo, se usa −ln(e<sup>s<sub>correcta</sub></sup>/Σe<sup>s</sup>) = ln(Σe<sup>s</sup>) − s<sub>correcta</sub>.",
    "<code>log_sum_exp</code> resta antes el máximo: así nunca se desborda aunque las puntuaciones sean enormes.",
    "<code>gather</code> saca, en cada posición, la puntuación de la palabra correcta. La media de todas es la pérdida.",
])}
"""


def adamw(d, f):
    o, g = d["optimizacion"], d["global"]
    gr, ad = o["gradiente"], o["adam"]
    EP = g["entrenamiento"]["paso"]
    a, de = EP["antes"], EP["despues"]
    pasos = [
        ("bwd", "Pérdida del texto", nf(EP["perdida_antes"], 4), "ℓ̄ = media de −ln p(correcta)", f"con el modelo del paso 702 y el texto de Zuzanna: {EP['perdida_antes']}", "El punto de partida."),
        ("upd", "Gradiente (backward)", "3,4 M números", "g = ∂ℓ̄ / ∂w para cada peso", f"para el primer número de la fila de «girl» en el Embedding: g = {EP['g_bruto']:.3e}", "Hacia dónde mover cada peso para bajar la pérdida."),
        ("upd", "Recorte", f"× {nf(EP['escala'], 4)}", "si ‖g‖ &gt; 1: g ← g / ‖g‖", f"‖g‖ = {nf(EP['norma'], 4)} → todos × {nf(EP['escala'], 4)} → g = {a['g']:.3e}", "Un texto raro da gradientes grandes; se frenan."),
        ("upd", "Media de gradientes (m)", f"{de['m']:.3e}", "m ← 0,9·m + 0,1·g", f"0,9·({a['m']:.3e}) + 0,1·({a['g']:.3e}) = {de['m']:.3e}", "La dirección, suavizada con la historia."),
        ("upd", "Media de cuadrados (v)", f"{de['v']:.3e}", "v ← 0,95·v + 0,05·g²", f"0,95·{a['v']:.3e} + 0,05·{a['g'] ** 2:.3e} = {de['v']:.3e}", "El tamaño típico de los gradientes de este peso."),
        ("upd", "El peso nuevo", f"{de['w']:.7f}", "w ← w·(1 − lr·λ) − lr · m / √v", f"{a['w']:.7f}·(1 − {EP['lr']:.3e}·0,1) − {EP['lr']:.3e}·({de['m']:.3e}) / {math.sqrt(de['v']):.3e} = {de['w']:.7f}", "Un paso diminuto en la buena dirección."),
        ("upd", "Resultado", f"{nf(EP['perdida_antes'], 3)} → {nf(EP['perdida_despues'], 3)}", "ℓ̄(pesos nuevos) &lt; ℓ̄(pesos viejos)", f"lo mismo con los 3.413.120 pesos a la vez → pérdida {EP['perdida_despues']}", "Repetido cientos de veces, esto es entrenar."),
    ]
    return "Aprender: gradiente, AdamW y learning rate", f"""
<p class="entradilla">Ya sabemos cuánto se equivoca el modelo. Ahora, cómo corregirlo: mover cada uno de sus 3,4 millones
de números un poquito en la dirección que baja la pérdida.</p>
{frase("Para cada peso se calcula el gradiente (cuánto subiría la pérdida si el peso subiera un poquito); se frenan los gradientes si son demasiado grandes; y AdamW mueve cada peso en contra de su gradiente, con pasos más prudentes en los pesos cuyos gradientes saltan mucho; el learning rate dice cuánto se mueve y cambia a lo largo del entrenamiento.")}
<h2>El gradiente: hacia dónde bajar</h2>
<p>Imagina que estás en una montaña con niebla y quieres bajar: miras hacia dónde baja el suelo y das un paso. El
<b>gradiente</b> es esa pendiente, para cada peso: cuánto cambia la pérdida si el peso sube un poquito. PyTorch lo calcula para
todos los pesos de una vez, recorriendo las cuentas hacia atrás (<i>backward</i>, retropropagación).</p>
<p>Se puede comprobar a mano. En un modelo pequeño sin entrenar, el gradiente de un peso de la fila de «{e(gr["palabra"].strip())}»
era {gr["valor"]}. Si ese peso sube {gr["empujon"]}, la pérdida debería cambiar ≈ {gr["valor"]} × {gr["empujon"]} = {gr["cambio_previsto"]}.
Cambió {gr["cambio_real"]}. El gradiente acierta.</p>
<h2>AdamW: pasos inteligentes</h2>
<p>Bajar siempre «gradiente × un número fijo» funciona, pero mal: algunos pesos tienen gradientes enormes y ruidosos y
otros pequeños pero constantes. <b>AdamW</b> guarda para cada peso dos medias de su historia: <b>m</b>, la media de los
gradientes (hacia dónde va de verdad) y <b>v</b>, la media de sus cuadrados (cuánto se mueve normalmente). El paso es
m/√v: prudente si el gradiente salta mucho, más largo si es pequeño pero constante. Además, cada paso encoge un poquito todos
los pesos (<i>weight decay</i>), para que ninguno crezca sin necesidad.</p>
{codigo("src/llm/training/optimizer.py", "AdamW.step", [
    "<code>bias_correction</code>: m y v empiezan en 0 y tardan en «arrancar»; estos factores lo compensan al principio.",
    "<code>parameter.mul_(1 - lr * weight_decay)</code>: encoger el peso (desacoplado del gradiente: por eso «AdamW» y no «Adam»).",
    "Actualizar m (media de gradientes) y v (media de cuadrados) con las proporciones β₁ = 0,9 y β₂ = 0,95.",
    "<code>addcdiv_</code>: peso −= lr · m / (√v + ε).",
])}
<h2>El learning rate: subir, y luego bajar despacio</h2>
<p>El <b>learning rate</b> (lr) es el tamaño del paso. Al principio, con los pesos al azar, los gradientes no son fiables:
se empieza con pasos pequeños y se va subiendo durante 100 pasos (<b>calentamiento</b>). Después baja en forma de coseno hasta
un mínimo, para afinar al final.</p>
{figura(f["lr"], "El learning rate real del entrenamiento: sube 100 pasos hasta 0,001 y baja en coseno hacia 0,0001.")}
{codigo("src/llm/training/optimizer.py", "cosine_learning_rate", ["Línea recta durante el calentamiento; luego medio coseno de max a min."])}
<h2>El recorte: que ningún paso sea desproporcionado</h2>
<p>Un lote raro puede producir un gradiente gigantesco que estropee en un paso lo aprendido en cientos. El <b>recorte</b> mide el
tamaño de todos los gradientes juntos (como si fueran un solo vector) y, si pasa de 1, los encoge todos en la misma proporción.</p>
{codigo("src/llm/training/optimizer.py", "clip_gradient_norm", [
    "La norma global: raíz de la suma de todos los gradientes al cuadrado (las sumas en 64 bits).",
    "El factor es min(1, 1/norma): si la norma ya es pequeña, se multiplica por 1 y nada cambia.",
    "Todo se calcula sin salir de la GPU y solo se pide el número una vez al final (ver la fase 3).",
])}
<h2>Cómo se conecta todo: un paso real con el texto de Zuzanna</h2>
<p>Partimos del modelo del paso 702 con su AdamW guardado (sus medias de 702 pasos), damos un paso más usando solo el texto
de ejemplo y seguimos un único peso de los 3,4 millones: el primer número de la fila de «girl» en el Embedding.</p>
{cadena(pasos)}
"""


def entrenamiento(d, f):
    en, run = d["entrenamiento"], d["run"]
    s = run["settings"]
    val = [m for m in d["metrics"] if "val_loss" in m]
    return "El entrenamiento completo", f"""
<p class="entradilla">Juntando todo: el bucle de entrenamiento repite cientos de veces «sacar un lote, medir el error,
calcular gradientes, recortar, corregir», mide de vez en cuando con cuentos no vistos y guarda el progreso.</p>
{frase("Cada paso saca 32 trozos de 128 piezas al azar, calcula la pérdida, los gradientes, los recorta y deja que AdamW corrija los pesos; cada 100 pasos mide la pérdida con cuentos de validación y cada 200 guarda un checkpoint; en 15 minutos de CPU, 702 pasos bajaron la pérdida de validación de 9,22 a 3,11.")}
<h2>Un paso</h2>
{codigo("src/llm/training/loop.py", "train_one_step", [
    "Ajusta el learning rate del paso (coseno con calentamiento).",
    "Saca un lote y lo manda donde esté el modelo (CPU o GPU).",
    "<code>zero_grad</code> borra los gradientes del paso anterior (si no, se irían sumando).",
    "Predice (con la precisión pedida: 32 bits en CPU, bf16 en GPU), mide la pérdida en 32 bits, retropropaga, recorta y corrige.",
])}
<h2>Los ajustes que usamos</h2>
{tabla(["ajuste", "valor", "qué es"], [
    ["lote", s["batch_size"], "trozos por paso"], ["learning rate máximo", s["max_learning_rate"], "tamaño del paso tras calentar"],
    ["learning rate mínimo", s["min_learning_rate"], "al final del coseno"], ["calentamiento", s["warmup_steps"], "pasos subiendo el lr"],
    ["pasos previstos", s["total_steps"], "programa del lr"], ["weight decay", s["weight_decay"], "cuánto se encogen los pesos"],
    ["β₁, β₂", ", ".join(map(str, s["betas"])), "memoria de AdamW"], ["recorte", s["grad_clip"], "norma máxima de los gradientes"],
], numericas=(1,))}
<h2>Lo que pasó</h2>
{figura(f["curva"], "La pérdida real de runs/tiny: los lotes de entrenamiento (azul) y la validación con cuentos no vistos (naranja).")}
<p>La pérdida de validación bajó de {nf(val[0]["val_loss"], 2)} a {nf(val[-1]["val_loss"], 2)}. Que la de validación baje igual que la de
entrenamiento es la prueba de que el modelo aprende a escribir y no solo memoriza: esos cuentos nunca los usó para aprender.
Se paró en el paso 702 de 800 porque el tope eran 15 minutos.</p>
<h2>Guardar y retomar: los checkpoints</h2>
<p>Un <b>checkpoint</b> es una foto del entrenamiento: los pesos, la memoria de AdamW (m y v), el número de paso, la configuración
y el estado del azar que elige los lotes. Con todo eso, parar y retomar da <b>exactamente</b> el mismo resultado que no haber
parado (lo comprueba un test). Guardamos el paso 0 (el modelo recién nacido, para comparar), cada 200 pasos y el final.
Cada uno ocupa {nf(en["checkpoint"]["mb"], 1)} MB. Al cargarlos, <span class="mono">weights_only=True</span> garantiza que
solo se leen números y nunca se ejecuta código.</p>
{codigo_libre("En la terminal", f'''uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \\
    --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid
uv run python -m llm.train --data data/tinystories-valid --out runs/tiny --max-minutes 15
uv run python -m llm.train --out runs/tiny --resume        # seguir donde se quedó''', [
    "El primer comando convierte los cuentos en números (≈ 5 s).",
    "El segundo entrena: imprime la pérdida cada 10 pasos y la de validación cada 100, y guarda en runs/tiny/ el run.json (la configuración), metrics.jsonl (una línea por medida) y los checkpoints.",
])}
"""

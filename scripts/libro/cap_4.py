"""Parte IV: usar el modelo (generar, temperatura y muestreo, filtros, caché, evaluar) y la cadena completa."""

import math

from componentes import cadena, codigo, codigo_libre, e, figura, frase, nf, pc, recuadro, tabla, vis


def generar(d, f):
    G = d["generar"]
    p0 = G["pasos"][0]
    filas = "".join(f"<tr><td class='mono'>{e(' '.join(vis(t) for t in s['contexto'][-4:]))}</td><td class='mono'>{e(vis(s['top'][0][0]))} {pc(s['top'][0][1], 1)}</td><td class='n'>{s['azar']:.3f}</td><td class='mono'><b>{e(vis(s['elegido']))}</b></td></tr>" for s in G["pasos"][:8])
    T = G["textos"]
    return "Generar texto: temperatura y muestreo", f"""
<p class="entradilla">El modelo solo sabe dar porcentajes para la palabra siguiente. Para escribir un cuento, se elige
una palabra, se añade al texto y se vuelve a preguntar. Cómo se elige cambia mucho el resultado.</p>
{frase("En cada vuelta se toman las puntuaciones de la última posición, se dividen por la temperatura, se convierten en porcentajes y se lanza un número al azar entre 0 y 1: gana la palabra en cuyo tramo cae; temperatura baja = texto seguro pero repetitivo, alta = variado pero con más errores, 0 = siempre la más probable.")}
<h2>Lanzar el azar</h2>
<p>Se ponen los porcentajes uno detrás de otro en una regla de 0 a 1 (el <b>acumulado</b>) y se lanza un número al azar. Tras
«Once upon a time», la coma ocupa el tramo de {p0["tramo"][0]:.4f} a {p0["tramo"][1]:.4f} (un {pc(p0["prob_elegido"], 1)} de la regla);
el azar fue {p0["azar"]:.4f}, que cae dentro: sale la coma. Las primeras vueltas del cuento:</p>
<table><tr><th>tras</th><th>favorita</th><th class="n">azar</th><th>elige</th></tr>{filas}</table>
{codigo("src/llm/model/generation.py", "choose_next_token", [
    "Temperatura 0: siempre la más probable (<code>argmax</code>).",
    "Si no: puntuaciones ÷ temperatura, filtros opcionales (capítulo siguiente), porcentajes y acumulado.",
    "<code>searchsorted</code> busca en qué tramo de la regla cae el número al azar.",
])}
<h2>La temperatura</h2>
<p>Dividir las puntuaciones por la <b>temperatura</b> <i>T</i> antes de softmax cambia lo «seguro» que está el modelo. Con
<i>T</i> &lt; 1 las diferencias se agrandan y la favorita se lleva casi todo; con <i>T</i> &gt; 1 se igualan y salen más palabras
raras. Las mismas puntuaciones con tres temperaturas:</p>
{figura(f["temperaturas"], "A temperatura 0,5 la coma se lo lleva todo; a 1,5 las demás opciones ganan peso.")}
<div class="dos"><div><p><b>Temperatura 0</b> (siempre la más probable):</p><div class="texto-cuento">{e(T["temperatura_0"][:300])}…</div></div>
<div><p><b>Temperatura 1,5</b> (muy arriesgado):</p><div class="texto-cuento">{e(T["temperatura_1_5"][:300])}…</div></div></div>
<p>Con 0 es correcto pero repetitivo («She was very happy. She wanted to play with her friends»); con 1,5 se desordena.
La temperatura por defecto del proyecto es 0,8.</p>
<h2>El antes y el después</h2>
<div class="dos"><div><p><b>Paso 0</b> (pesos al azar):</p><div class="texto-cuento">{e(T["sin_entrenar"][:330])}…</div></div>
<div><p><b>Paso 702</b> (15 min de entrenamiento):</p><div class="texto-cuento">{e(T["entrenado"][:330])}…</div></div></div>
{codigo_libre("En la terminal", '''uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --step 0      # sin entrenar
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time"                # el último checkpoint
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 0
uv run python -m llm.generate --run runs/tiny --prompt "Tom and his dog" --seed 7 --top-k 40''')}
"""


def filtros(d, f):
    F = d["filtros"]
    R = F["detalle"]
    return "Filtros: top-k y top-p", f"""
<p class="entradilla">Con 10.000 palabras posibles, aunque cada palabra absurda tenga un porcentaje diminuto, todas juntas
suman bastante: tarde o temprano sale una. Los filtros las quitan antes de lanzar el azar.</p>
{frase("Antes de lanzar el azar se quitan las palabras improbables: con top-k quedan las k mejores (siempre el mismo número) y con top-p quedan las mejores hasta sumar p (pocas si el modelo está seguro, muchas si duda); a las quitadas se les pone 0 %, las que quedan se reparten el 100 %, y la temperatura se aplica antes.")}
<h2>top-k y top-p con números reales</h2>
<p>Tras «{e(F["contexto"])}», sin filtros «girl» tiene un {pc(R[0]["antes"])} y «boy» un {pc(R[1]["antes"])}. Con <b>top-k = {F["top_k"]}</b>
quedan {F["quedan"]["top_k"]} palabras y «girl» sube a {pc(R[0]["top_k"])} (se reparte lo que tenían las quitadas). Con
<b>top-p = {F["top_p"]}</b> se ordenan de mayor a menor y se acumula ({", ".join(pc(r["acumulado"]) for r in R[:4])}, …) hasta llegar
al 90 %: hacen falta <b>{F["quedan"]["top_p"]}</b> palabras.</p>
{figura(f["filtros"], "Los porcentajes de las 12 primeras palabras sin filtro, con top-k 5 y con top-p 0,9.")}
<p>La gracia de top-p es que se adapta: cuando el modelo está seguro deja una sola palabra; cuando duda, cientos.
En un cuento de 30 palabras:</p>
{figura(f["nucleo"], "Tras «Once upon a time» solo queda 1 palabra (la coma); tras «a big», más de 1.300.")}
{codigo("src/llm/model/generation.py", "filter_logits", [
    "top-k: todo lo que esté por debajo de la k-ésima puntuación pasa a −∞ (0 % tras softmax).",
    "top-p: se ordenan los porcentajes y se calcula lo que suman las palabras que van ANTES de cada una; si eso ya llega a p, la palabra sobra. La primera nunca se quita.",
])}
<h2>Los cuentos con distintos ajustes</h2>
{"".join(f"<p><b>{e(c['ajustes'])}</b></p><div class='texto-cuento'>{e(c['texto'][:260])}…</div>" for c in F["cuentos"][:4])}
<p>A temperatura 1,5, top-k 40 ordena mucho el texto; top-p 0,9 no tanto, porque la temperatura alta iguala los porcentajes
<b>antes</b> del filtro y el 90 % se llena de palabras.</p>
"""


def cache(d, f):
    C = d["cache"]
    return "La memoria de claves y valores (KV cache)", f"""
<p class="entradilla">Generar sin trucos es lento: para cada palabra nueva, el modelo vuelve a calcular todo el texto
anterior, aunque ya lo había calculado en la vuelta anterior.</p>
{frase("Al escribir, se guardan en una memoria, una por bloque, las claves (ya giradas) y los valores de las palabras ya leídas; en cada vuelta solo se calcula la palabra nueva, que compara su consulta con todas las claves guardadas; el texto es idéntico y se hacen 62 veces menos cuentas.")}
<h2>Qué se guarda y por qué basta</h2>
<p>La palabra nueva solo «toca» a las anteriores en un sitio: la atención. Y de ellas solo usa dos cosas: sus <b>claves</b> (para
comparar) y sus <b>valores</b> (para mezclar). Por la máscara, la clave y el valor de una palabra nunca cambian al añadir
palabras detrás. Así que basta con guardar, en cada uno de los 4 bloques, las K y V de las palabras ya leídas:</p>
{tabla(["lo que el modelo calcula para una palabra", "¿se guarda?"], [["su clave K (ya girada), en cada bloque", "sí"], ["su valor V, en cada bloque", "sí"], ["su consulta Q", "no: solo servía para su propia predicción"], ["sus porcentajes de atención, SwiGLU, su vector", "no"], ["sus 10.000 puntuaciones", "no"]])}
<h2>Cuánto se ahorra</h2>
<p>Escribiendo 120 palabras tras un comienzo de 4, sin caché se procesan {nf(C["posiciones_sin"])} posiciones; con caché,
{nf(C["posiciones_con"])}: <b>{C["veces_menos"]} veces menos</b>. En tiempo, en nuestra CPU compartida, fue {C["rango"]} más rápido
(el coste fijo de cada vuelta pesa mucho en un modelo tan pequeño). El texto, idéntico: lo comprueba un test.</p>
{codigo("src/llm/model/attention.py", "KVCache.append", [
    "La primera vez se reserva el espacio para todo el contexto (128 posiciones) de una vez.",
    "Cada vuelta escribe sus filas en su sitio, sin copiar las anteriores. Una primera versión copiaba todo en cada vuelta (<code>torch.cat</code>) y se comía casi toda la ganancia: 2,2× frente a 3,8×.",
])}
{recuadro("Límite", "<p>La caché solo sirve mientras el texto cabe en la ventana de 128 piezas. Después, cada palabra se calcula como antes sobre las últimas 128, para que el texto siga siendo idéntico.</p>", "ojo")}
"""


def evaluar(d, f):
    E = d["evaluar"]
    T = E["tabla"]["results"]
    preg = "".join(f"<tr><td class='mono'>…{e(q['contexto'][-55:].replace(chr(10), ' '))}</td><td class='mono'><b>{e(q['respuesta'].strip())}</b></td><td class='mono'>{e(', '.join(w.strip() or vis(w) for w, _ in q['despues'][:3]))}</td><td>{q['acierto_despues']}</td></tr>" for q in E["preguntas"][:6])
    return "Evaluar: perplejidad y examen", f"""
<p class="entradilla">Leer cuentos «a ojo» no sirve para comparar dos modelos: el azar hace que dos cuentos del mismo modelo
salgan muy distintos. Hace falta un número fijo, medido con textos que el modelo nunca usó para aprender.</p>
{frase("Se toman cuentos de validación y se mide de dos formas: la perplejidad (e elevado a la pérdida media, «entre cuántas palabras duda») y un examen de 100 palabras tapadas, mirando si acierta a la primera (top-1) o entre sus 5 favoritas (top-5); siempre las mismas ventanas y las mismas preguntas, para poder comparar.")}
<h2>Perplejidad</h2>
<p>Se cortan las primeras 512 ventanas de 128 piezas de la validación (65.536 predicciones), siempre las mismas, y se calcula la
pérdida media. Con el modelo del paso 702: pérdida {nf(E["perdida"], 4)} → perplejidad e<sup>{nf(E["perdida"], 4)}</sup> = <b>{nf(E["perplejidad"], 1)}</b>.</p>
<h2>El examen de completar</h2>
<p>De la validación se eligen 100 posiciones (con una semilla fija) donde hay una palabra entera de 3 letras o más, con 32 piezas del
mismo cuento delante. Algunas preguntas reales y lo que respondió el modelo:</p>
<table><tr><th>contexto</th><th>respuesta</th><th>sus 3 favoritas</th><th>resultado</th></tr>{preg}</table>
<p>Los fallos son razonables («big» en vez de «puddle»): el modelo ya sabe qué tipo de palabra va, aunque no siempre cuál.</p>
<h2>Checkpoint a checkpoint</h2>
{tabla(["paso", "pérdida", "perplejidad", "top-1", "top-5"], [[r["step"], nf(r["loss"], 4), nf(r["perplexity"], 1), pc(r["top1"], 0), pc(r["top5"], 0)] for r in T], numericas=(0, 1, 2, 3, 4))}
{figura(f["evaluacion"], "La perplejidad baja y los aciertos suben con el entrenamiento; la mayor mejora es al principio.")}
<p>El modelo recién nacido da perplejidad ≈ 10.000: reparte por igual entre todo el vocabulario (−ln(1/10.000) = 9,21). Que salga
eso es una buena comprobación de que las cuentas están bien. Con 100 preguntas, cada una vale un 1 %: diferencias de 1–3 puntos
son ruido (el top-5 baja de 43 % a 42 % entre los pasos 400 y 600 sin que el modelo empeore).</p>
{codigo("src/llm/evaluation.py", "perplexity", [
    "Ventanas sin solaparse que empiezan en 0, 128, 256…: cada checkpoint hace exactamente las mismas predicciones.",
    "<code>window</code> permite medir con ventanas más cortas que el contexto, para comparar modelos de contexto distinto (fase 3).",
    "La media de cada lote se multiplica por sus predicciones para sumar bien aunque un lote sea más corto.",
])}
{codigo_libre("En la terminal", "uv run python -m llm.evaluate --run runs/tiny        # una fila por checkpoint y evaluation.json")}
"""


def todo_junto(d, f):
    g, M = d["global"], d["global"]["modelo"]
    F, EP, G = M["seguir"], g["entrenamiento"]["paso"], g["generar"]
    EV = d["evaluar"]["tabla"]["results"][-1]
    traza = g["tokenizador"]["trazas"][" girl"]
    gi = F["posicion"]
    P = M["posiciones"][:-1]
    v = lambda a: "[" + ", ".join(("+" if x >= 0 else "−") + f"{abs(x):.3f}" for x in a) + ", …]"
    pasos = [
        ("tk", "Letras → bytes", "5 bytes", "UTF-8: cada letra → su byte", "«␣girl» → 32 103 105 114 108", "Lo que el ordenador guarda."),
        ("tk", "Bytes → una pieza", f"{len(traza) - 1} fusiones", "mientras haya parejas conocidas: fusionar la de menor rango", " → ".join(f"{'+'.join(s['fusion'])} (rango {s['rango']})" for s in traza[1:]), "Capítulo del tokenizador."),
        ("tk", "Pieza → id", str(g["ids"][gi]), "id = vocabulario[pieza]", f"«␣girl» → {g['ids'][gi]} · el texto entero → {len(g['ids'])} ids", "Lo único que verá el modelo."),
        ("fwd", "Embedding", f"‖x‖ = {F['norma_x']}", f"x = E[{g['ids'][gi]}] (128 números)", f"x = {v(F['x'])}", "Leer la fila 473 de la tabla."),
        ("fwd", "RMSNorm", f"÷ {F['rms']:.4f}", "rms = √(media(x²) + ε) = ‖x‖ / √128", f"{F['norma_x']} / √128 = {F['norma_x'] / math.sqrt(128):.4f} → n = {v(F['n'])}", "Tamaño típico 1."),
        ("fwd", "Atención (× 4 bloques)", "mira atrás", "a<sub>j</sub> = softmax(q′·k′<sub>j</sub> / √32) ; salida = Σ a<sub>j</sub>v<sub>j</sub> · W<sub>O</sub>",
         "<br>".join(f"bloque {b + 1}: " + ", ".join(f"c{h}→«{vis(t)}» {pc(F['mira_pct'][b][h], 0)}" for h, t in enumerate(heads)) for b, heads in enumerate(F["mira"])), "«girl» solo puede mirar «Once upon a time , a girl»."),
        ("fwd", "Sumar + SwiGLU + sumar", f"‖x‖ {M['normas'][0][gi]:.1f} → {M['normas'][4][gi]:.1f}", "h = x + atención(·) ; y = h + SwiGLU(·)", " → ".join(f"{r[gi]:.1f}" for r in M["normas"]), "Cuatro bloques sumando correcciones."),
        ("fwd", "RMSNorm final", "z", "z = y / √(media(y²) + ε) · g", f"z = {v(F['z'])}", "El vector final de «girl»."),
        ("fwd", "Puntuación de «named»", f"{F['logit']:.4f}", "s(w) = z · U[w]", f"s(«␣named») = {F['logit']:.4f} (la más alta de las 10.000)", "Parecido entre el vector final y la fila de «named»."),
        ("bwd", "Porcentaje", pc(F["p"], 2), "p = e<sup>s − logΣexp</sup>", f"e^({F['logit']:.4f} − {F['logsumexp']:.4f}) = {F['p']:.4f}", "Le da el 87 % a la correcta."),
        ("bwd", "Pérdida de esta posición", f"{F['perdida']:.4f}", "ℓ = −ln p", f"−ln {F['p']:.5f} = {F['perdida']:.4f}", "Pequeña: acertó con seguridad."),
        ("bwd", "Pérdida del texto", nf(M["perdida_media"], 4), f"ℓ̄ = (1/{len(P)}) Σ ℓ<sub>t</sub>", f"({' + '.join(f'{p['perdida']:.2f}' for p in P[:6])} + …) / {len(P)} = {M['perdida_media']}", "Zuzanna pesa mucho."),
        ("upd", "Gradiente", "3,4 M números", "g = ∂ℓ̄ / ∂w", f"para E[«␣girl»][0]: g = {EP['g_bruto']:.3e}", "Hacia dónde mover este peso."),
        ("upd", "Recorte", f"× {nf(EP['escala'], 3)}", "si ‖g‖ &gt; 1: g ← g / ‖g‖", f"‖g‖ = {nf(EP['norma'], 4)} → g = {EP['antes']['g']:.3e}", "Un texto raro da gradientes grandes: se frenan."),
        ("upd", "AdamW", "w nuevo", "w ← w(1 − lr·λ) − lr·m / √v", f"w: {EP['antes']['w']:.7f} → {EP['despues']['w']:.7f}", "Un paso diminuto en la buena dirección."),
        ("upd", "Resultado", f"{nf(EP['perdida_antes'], 3)} → {nf(EP['perdida_despues'], 3)}", "ℓ̄(nuevos) &lt; ℓ̄(viejos)", f"{EP['perdida_antes']} → {EP['perdida_despues']}", "Repetido 702 veces: entrenar."),
        ("gen", "Usar: generar", f"{G['tokens']} piezas", "p = softmax(filtros(s / T)) ; azar", f"T = {G['temperatura']}, top-k {G['top_k']}, top-p {G['top_p']} → «{e(G['texto'].replace(chr(10), '⏎')[:55])}…»", "Con caché: mismo texto, más rápido."),
        ("gen", "Usar: evaluar", nf(EV["perplexity"], 1), "PPL = e<sup>ℓ̄ en validación</sup>", f"e^{nf(EV['loss'], 4)} = {nf(EV['perplexity'], 2)} (el texto de Zuzanna: {nf(M['perplejidad'], 1)})", "Con 65.536 predicciones nunca vistas."),
    ]
    return "Cómo se conecta todo: de las letras al peso corregido", f"""
<p class="entradilla">Todas las piezas en una sola cadena. Seguimos una predicción que el modelo hace bien —tras «girl» viene
«named»— desde las letras hasta el peso que la corrige, y luego cómo se usa el modelo para escribir y medirse.</p>
<p>Colores de las cajitas: morado, tokenizador; azul, el modelo hacia delante; naranja, medir el error; verde, aprender;
amarillo, usar el modelo.</p>
{cadena(pasos)}
{tabla(["cálculo", "usa", "produce", "lo usa después"], [
    ["tokenizador", "texto", "ids", "Embedding"], ["Embedding", "ids", "vectores de 128", "bloques"], ["atención", "vectores", "corrección (información de las anteriores)", "atajo"],
    ["SwiGLU", "vector", "corrección (proceso)", "atajo"], ["capa de salida + softmax", "vector final", "10.000 porcentajes", "pérdida, generar"],
    ["cross_entropy", "porcentajes + respuesta", "pérdida", "backward, evaluar"], ["backward", "pérdida", "gradientes", "recorte"],
    ["AdamW", "gradientes", "pesos nuevos", "el siguiente paso"], ["generate", "modelo + comienzo", "texto", "—"], ["perplexity / examen", "modelo + validación", "números", "comparar modelos"],
])}
"""

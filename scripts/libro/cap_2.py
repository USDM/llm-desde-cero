"""Parte II (segunda mitad): la atención y el Transformer completo."""

import math

from componentes import cadena, codigo, e, figura, frase, nf, pc, recuadro, tabla, vector, vis


def _v(a, d=3):
    return "[" + ", ".join(("+" if x >= 0 else "−") + f"{abs(x):.{d}f}" for x in a) + "]"


def _p(x, d=3):
    return f"(−{abs(x):.{d}f})" if x < 0 else f"{x:.{d}f}"


def atencion(d, f):
    A, g = d["atencion"], d["global"]
    W = [w.strip() for w in A["palabras"]]
    L, H = len(W) - 1, 0
    x, q, qr, kr, v = A["x"][L], A["q"][H][L], A["q_girada"][H][L], A["k_girada"][H], A["v"][H]
    s, a = A["puntuaciones"][H][L], A["pesos"][H][L]
    ang = L
    pasos = [
        ("fwd", "Entrada", "4 números", "<i>x</i> = RMSNorm(Embedding(id))", f"x = {_v(x)}", "El vector de la palabra."),
        ("fwd", "Consulta, clave y valor", "3 × 4 números", "<i>Q</i> = <i>x</i>·W<sub>Q</sub><sup>T</sup> (igual K con W<sub>K</sub> y V con W<sub>V</sub>)",
         f"Q₀ = {' + '.join(f'{_p(x[i])}·{_p(A["W_Q"][0][i])}' for i in range(4))} = {A['Q'][L][0]:.4f} → Q = {_v(A['Q'][L])}", "Cada número de Q es una suma de x por una fila de W<sub>Q</sub>."),
        ("fwd", "Partir en cabezas", "2 + 2", "cabeza h = números 2h y 2h+1", f"cabeza 0: q = {_v(q)}, k = {_v(A['k'][H][L])}, v = {_v(v[L])}", "Cada cabeza busca con su trozo. Seguimos la cabeza 0."),
        ("fwd", "RoPE", f"{ang} rad = {A['angulos'][L]:.1f}°", "α = posición · θ<sup>0</sup> ; q′ = (q₀ cos α − q₁ sen α , q₀ sen α + q₁ cos α)",
         f"cos {ang} = {math.cos(ang):.4f}, sen {ang} = {math.sin(ang):.4f} → q′ = {_v(qr)}", "La consulta, girada según su posición (las claves también, cada una con la suya)."),
        ("bwd", "Puntuaciones", f"{L + 1} números", "<i>s</i><sub>j</sub> = q′ · k′<sub>j</sub> / √2",
         "<br>".join(f"«{W[j]}»: ({_p(qr[0])}·{_p(k[0])} + {_p(qr[1])}·{_p(k[1])}) / 1,414 = {s[j]:.4f}" for j, k in enumerate(kr[:L + 1])), "Cuánto encaja lo que busca «time» con lo que ofrece cada palabra."),
        ("bwd", "Máscara", "−∞ al futuro", "<i>s</i><sub>i,j</sub> ← −∞ si j &gt; i",
         f"«time» es la última: no se tapa nada. Para «upon» (posición 1): {', '.join('−∞' if t is None else f'{t:.4f}' for t in A['con_mascara'][H][1])}", "Nadie mira palabras posteriores."),
        ("bwd", "Porcentajes", "suman 100 %", "a<sub>j</sub> = e<sup>s<sub>j</sub></sup> / Σ e<sup>s<sub>i</sub></sup>",
         " · ".join(f"«{W[j]}» {p * 100:.1f} %" for j, p in enumerate(a)), "Cuánta atención presta a cada una (sin entrenar, casi igual)."),
        ("upd", "Mezcla de valores", "2 números", "m = Σ a<sub>j</sub> · v<sub>j</sub>", " + ".join(f"{a[j]:.3f}·{_v(vj, 2)}" for j, vj in enumerate(v[:L + 1])) + f" = {_v(A['mezcla'][H][L])}", "Lo que se lleva de cada palabra."),
        ("upd", "Juntar cabezas", "4 números", "[m<sup>(0)</sup>, m<sup>(1)</sup>]", f"{_v(A['mezcla'][0][L])} y {_v(A['mezcla'][1][L])} → {_v(A['juntas'][L])}", "Las dos cabezas, una al lado de otra."),
        ("upd", "Proyección de salida", "4 números", "salida = juntas · W<sub>O</sub><sup>T</sup>", f"salida = {_v(A['salida'][L])}", "El nuevo vector de «time», con información de las anteriores."),
    ]
    she = g["modelo"]["she"]
    return "La atención: cada palabra mira a las anteriores", f"""
<p class="entradilla">Hasta aquí cada palabra se trata por separado. Pero el significado depende del contexto: «bank» no
es lo mismo en «river bank» que en «bank account», y «She» solo tiene sentido si sabemos a quién se refiere. La
<b>atención</b> es la única pieza del modelo donde las palabras se pasan información.</p>
{frase("Cada palabra saca de su vector tres vectores —consulta («qué busco»), clave («cómo me encuentran») y valor («qué entrego»)—; RoPE gira consultas y claves según la posición; la consulta de cada palabra se compara con las claves de ella misma y de las anteriores (nunca las posteriores), esas puntuaciones se convierten en porcentajes y el nuevo vector es la mezcla de los valores según esos porcentajes; todo esto en varias cabezas a la vez, que al final se juntan.")}
<h2>Consulta, clave y valor</h2>
<p>Piensa en un buscador de biblioteca. La <b>consulta</b> (Q) es lo que escribes en la barra de búsqueda; la <b>clave</b> (K)
es el título y las etiquetas de cada libro; el <b>valor</b> (V) es el contenido del libro. Comparar tu búsqueda con cada
título dice qué libros te interesan, y te llevas una mezcla de sus contenidos. En el modelo, Q, K y V salen del mismo vector
multiplicándolo por tres matrices distintas (W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>), que empiezan al azar y se aprenden.
Nadie le dice al modelo qué debe buscar: lo descubre entrenando.</p>
<h2>Puntuar, tapar el futuro y repartir</h2>
<p>La puntuación de cada pareja es el <b>producto escalar</b> de la consulta con la clave (multiplicar número a número y sumar),
dividido por la raíz del número de dimensiones para que no crezca demasiado. Una regla fija, la <b>máscara causal</b>, pone a
−∞ las puntuaciones con palabras posteriores: e<sup>−∞</sup> = 0, así que reciben 0 %. Sin esa regla, al entrenar el modelo
«copiaría» la respuesta mirando la palabra siguiente. Después, softmax convierte cada fila de puntuaciones en porcentajes.</p>
<h2>RoPE: marcar la posición girando</h2>
<p>Las puntuaciones, tal cual, no saben dónde está cada palabra: «el perro mordió al hombre» y «el hombre mordió al perro»
darían lo mismo. <b>RoPE</b> (<i>rotary position embedding</i>) arregla esto girando cada pareja de números de Q y K un
ángulo proporcional a la posición: la palabra 3 gira 3 veces más que la 1. Al comparar una consulta girada con una clave
girada, lo que cuenta es la <b>diferencia</b> de ángulos, es decir, la <b>distancia</b> entre las dos palabras. Cada pareja de
números gira a una velocidad distinta: las rápidas distinguen distancias cortas; las lentas, largas.</p>
<h2>Varias cabezas</h2>
<p>En vez de una sola búsqueda, el vector se parte en trozos (4 cabezas de 32 números en el modelo real) y cada cabeza hace
su propia atención. Así una puede buscar «el sujeto de la frase» y otra «la palabra anterior». Al final, los resultados se
juntan uno al lado de otro y una última matriz (W<sub>O</sub>) los mezcla.</p>
{codigo("src/llm/model/attention.py", "scaled_dot_product_attention", [
    "<code>scores</code>: todas las parejas consulta·clave de una vez, divididas por √d.",
    "La máscara pone −∞ donde está prohibido mirar; tras softmax eso es exactamente 0.",
    "<code>attention_weights @ values</code>: cada fila de porcentajes mezcla los valores.",
])}
{codigo("src/llm/model/attention.py", "MultiHeadSelfAttention.forward", [
    "Las posiciones empiezan donde acabe la caché (capítulo de generar); sin caché, en 0.",
    "<code>rearrange(..., \"b s (h d) -> b h s d\")</code> parte el vector de cada palabra en cabezas.",
    "RoPE gira consultas y claves; con caché, las claves giradas se guardan para no volver a calcularlas.",
    "La máscara permite a cada consulta mirar las claves de su posición o anteriores.",
    "Al final se juntan las cabezas y se multiplica por la matriz de salida.",
])}
<h2>Cómo se conecta todo: «time», cuenta a cuenta</h2>
<p>Seguimos la palabra «time» de «Once upon a time» por la cabeza 0 de un modelo en miniatura (vectores de 4 números,
2 cabezas de 2), sin entrenar, para que todas las cuentas quepan. Los números son los que calculó el código.</p>
{cadena(pasos)}
<h2>La atención de verdad, en el modelo entrenado</h2>
<p>Así reparte la atención el modelo real (ya entrenado) con el texto de Zuzanna. Cada fila es una palabra; cada columna,
una palabra a la que puede mirar; cuanto más oscuro, más porcentaje. El triángulo gris es el futuro: prohibido. En naranja,
la fila de «She».</p>
{figura(f["atencion_b1"], "En el bloque 1 la atención está muy repartida: el modelo aún no ha decidido qué es importante.")}
{figura(f["atencion_b4"], "En el bloque 4, muchas cabezas dejan casi toda la atención en un punto «.» y la cabeza 1 hace que «She» se mire a sí misma.")}
{recuadro("Por qué tantas cabezas miran a un punto", f"""<p>Los porcentajes de una fila tienen que sumar 100 %. Si una cabeza no
encuentra nada útil que mirar, tiene que «aparcar» la atención en algún sitio, y muchas aprenden a dejarla en una pieza
neutra (un punto, el inicio) cuyo valor casi no cambia nada. Pasa incluso en modelos grandes. Y una limitación visible de
nuestro modelo pequeño: «She» casi no mira a «Zuzanna» (como mucho un
{pc(max(max(h[she][i] for i in range(len(g['tokens'])) if g['tokens'][i] == ' Z') for l in g['modelo']['atencion'] for h in l), 0)});
todavía no resuelve bien a quién se refieren los pronombres.</p>""", "idea")}
"""


def transformer(d, f):
    M, g = d["modelo"], d["global"]
    C, W = M["conexion"], [w.strip() for w in M["palabras"]]
    best = M["predicciones"][-1]["top"][0][0].strip()
    partes = list(g["modelo"]["parametros"].items())
    pila = """<div class="pila">
<div class="capa">números de las piezas <span class="mono">(1, 4)</span></div><div class="flechita">↓</div>
<div class="capa">Embedding → vectores <span class="mono">(1, 4, 128)</span></div><div class="flechita">↓</div>
<div class="bloque"><div class="t">BLOQUE × 4</div>
<div class="capa">RMSNorm → atención</div><div class="suma">+ sumar al vector (atajo)</div>
<div class="capa">RMSNorm → SwiGLU</div><div class="suma">+ sumar al vector (atajo)</div></div><div class="flechita">↓</div>
<div class="capa">RMSNorm final</div><div class="flechita">↓</div>
<div class="capa">capa de salida → 10.000 puntuaciones por posición <span class="mono">(1, 4, 10000)</span></div><div class="flechita">↓</div>
<div class="capa">softmax → porcentajes de la palabra siguiente</div></div>"""
    pasos = [
        ("fwd", "Embedding", "4 números", "x = E[id]", f"fila {M['ids'][-1]} de la tabla → x = {_v(C['x'])}", "El vector inicial."),
        ("fwd", "RMSNorm (1.ª)", f"÷ {C['rms_1']:.3f}", "n = x / √(media(x²) + ε) · g", f"√((({C['x'][0]:.3f})² + ({C['x'][1]:.3f})² + {C['x'][2]:.3f}² + ({C['x'][3]:.3f})²)/4) = {C['rms_1']:.4f} → n = {_v(C['n_1'])}", "Mismo vector, tamaño 1."),
        ("bwd", "Atención", "corrección c", "c = atención(n) (capítulo anterior)", f"c = {_v(C['atencion'])}", "Lo que trae de las palabras anteriores."),
        ("upd", "Sumar (atajo)", "x + c", "h = x + c", " · ".join(f"{C['x'][i]:.3f} {'+' if C['atencion'][i] >= 0 else '−'} {abs(C['atencion'][i]):.3f} = {C['tras_atencion'][i]:.3f}" for i in range(4)), "Se suma, no se reemplaza: lo que traía sigue ahí."),
        ("fwd", "RMSNorm (2.ª) + SwiGLU", "corrección f", "f = W₂(SiLU(W₁n₂) ⊙ W₃n₂)", f"n₂ = {_v(C['n_2'])} → f = {_v(C['swiglu'])}", "El taller procesa lo que la palabra sabe ahora."),
        ("upd", "Sumar (atajo) = sale del bloque 1", "h + f", "y = h + f", f"y = {_v(C['sale_bloque_1'])}", "Un bloque completo."),
        ("fwd", "Bloque 2 y RMSNorm final", f"÷ {C['rms_final']:.3f}", "las mismas cuentas con otros pesos; z = y / √(media(y²) + ε)", f"sale del bloque 2: {_v(C['antes_norma_final'])} → z = {_v(C['final'])}", "El vector final de «time»."),
        ("upd", "Puntuación de una palabra", f"{C['logit_mejor']:.4f}", "s(w) = z · U[w]", f"para «{best}»: {' + '.join(f'{_p(C['final'][i])}·{_p(C['fila_mejor'][i])}' for i in range(4))} = {C['logit_mejor']:.4f}", "Se hace con las 10.000 filas de la capa de salida."),
        ("upd", "Porcentaje", pc(C["prob_mejor"], 4), "p(w) = e<sup>s(w) − máx</sup> / Σ e<sup>s(u) − máx</sup>", f"e<sup>0</sup> / {C['suma_exponenciales']:.1f} = {pc(C['prob_mejor'], 4)} (≈ 1/10.000)", "Sin entrenar, todas rondan el 0,01 %."),
    ]
    lens = "".join(f"<tr><td>{e(r['tras'])}</td>" + "".join(f"<td class='mono'>{e(vis(w))} {pc(p, 0)}</td>" for w, p in r["top"]) + "</tr>" for r in g["modelo"]["lente_named"])
    return "El Transformer completo", f"""
<p class="entradilla">Con todas las piezas, el modelo completo es casi una receta: convertir los números en vectores,
pasarlos por varios <b>bloques</b> idénticos y, al final, convertir cada vector en una puntuación para cada palabra posible.
Esta arquitectura se llama <b>Transformer</b>; la nuestra sigue el estilo de los modelos Llama.</p>
{frase("Los números de la frase se convierten en vectores; cada vector pasa por 4 bloques en los que la atención le añade información de las palabras anteriores y SwiGLU la procesa, sumando cada vez una corrección en lugar de reemplazarlo; al final, la capa de salida da a cada palabra posible una puntuación en cada posición, que softmax convierte en el porcentaje de que sea la siguiente.")}
<h2>El dibujo</h2>
{pila}
<h2>El atajo residual: sumar, no reemplazar</h2>
<p>Cada pieza de un bloque no sustituye el vector: le <b>suma</b> una corrección (<i>x</i> + atención(<i>x</i>)). Así, con muchos
bloques apilados, nada de lo anterior se pierde, y el vector va acumulando capas de información: qué palabra es, qué tiene
alrededor, qué es probable que venga. Normalizar <b>antes</b> de cada pieza (<i>pre-norm</i>) mantiene los números estables.
El vector de «girl» en el texto de ejemplo crece así bloque a bloque:</p>
{figura(f["crecimiento"], "El tamaño del vector de «girl» tras el Embedding y tras cada bloque: cada bloque suma información.")}
{codigo("src/llm/model/transformer.py", "TransformerBlock.forward", ["Dos líneas: atención con su atajo y SwiGLU con su atajo. La <code>cache</code> solo se usa al generar."])}
{codigo("src/llm/model/transformer.py", "TransformerLM.forward", [
    "Primero comprueba que el texto cabe en el contexto (128 piezas): si no, un error claro.",
    "Embedding → los 4 bloques → RMSNorm final → capa de salida. La forma de los datos solo cambia al principio y al final.",
])}
<h2>¿Dónde están los parámetros?</h2>
{tabla(["parte", "parámetros"], [[e(n), nf(v)] for n, v in partes] + [["<b>total</b>", f"<b>{nf(g['modelo']['total'])}</b>"]], numericas=(1,))}
<p>En un modelo tan pequeño, el 75 % son las dos tablas de palabras (Embedding y capa de salida). En los modelos grandes es al
revés: dominan los bloques. La cuenta exacta se puede hacer con una fórmula, y un test comprueba que coincide:
2·V·d + capas·(4·d² + 3·d·d<sub>ff</sub> + 2·d) + d = 3.413.120.</p>
<h2>No mira el futuro</h2>
<p>Una prueba sencilla: si cambiamos la última palabra («time» → «{e(M['causal']['palabra_cambiada'])}»), las predicciones de las
posiciones anteriores deben quedar idénticas. ¿Lo son? <b>{"Sí ✓" if M['causal']['anteriores_iguales'] else "No ✗"}</b>. La máscara funciona
también con todos los bloques apilados.</p>
<h2>Cómo se conecta todo: «time», de número a porcentaje</h2>
<p>Seguimos «time» por todo el modelo en miniatura (sin entrenar) hasta el porcentaje de su palabra favorita.</p>
{cadena(pasos)}
<h2>La predicción se va formando bloque a bloque</h2>
<p>Un truco para mirar dentro del modelo entrenado: al vector de una palabra tras cada bloque le aplicamos ya la norma final y
la capa de salida, como si el modelo terminara ahí. Tras «named», con el texto de Zuzanna:</p>
<table><tr><th>cortando tras</th><th>1.ª</th><th>2.ª</th><th>3.ª</th></tr>{lens}</table>
<p>El Embedding solo no sabe nada; en los bloques 2 y 3 ya sabe que viene un <b>nombre</b> («Tim») y el bloque 4 lo afina («Lily»).
Cada bloque añade una capa de comprensión sobre la anterior.</p>
"""

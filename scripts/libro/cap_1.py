"""Partes I y II (primera mitad): la idea, el tokenizador, los datos, los vectores y las capas básicas."""

from componentes import cadena, codigo, codigo_libre, e, fichas, figura, frase, nf, pc, recuadro, tabla, vector, vis


def prologo(d, f):
    g = d["global"]
    return "Prólogo: cómo leer este libro", f"""
<p class="entradilla">Este libro cuenta, de principio a fin, cómo construimos un modelo de lenguaje —la misma familia de
programas que hay detrás de los asistentes que escriben y conversan— escribiendo cada pieza a mano, en Python, sin usar
las piezas ya hechas de las librerías. Está pensado para quien no sabe nada de inteligencia artificial.</p>
<p>Todo lo que aparece aquí salió de un proyecto real, <b>llm-desde-cero</b>, hecho por fases y revisado pieza a pieza.
Los números de los ejemplos <b>no son inventados</b>: los calculó el propio código del proyecto con el modelo que
entrenamos (3,4 millones de números ajustables, 15 minutos en un ordenador sin tarjeta gráfica, cuentos infantiles en
inglés). Cuando el libro dice que el modelo le dio un 87 % a la palabra «named» después de «girl», es porque lo hizo.</p>
<h2>Cómo está organizado</h2>
<p>Los capítulos van de lo más sencillo a lo más complejo. Primero, la idea (Parte I): qué es un modelo de lenguaje y
cuál es el recorrido completo de un texto. Después, cada pieza (Parte II), cómo aprende (Parte III), cómo se usa
(Parte IV), cómo se hace más grande (Parte V) y cómo trabajamos (Parte VI). Al final hay una chuleta de comandos, un mapa
del código y un glosario con todas las palabras nuevas.</p>
<p>Cada pieza se explica siempre con las mismas preguntas: <b>qué es</b>, <b>por qué</b> hace falta, <b>para qué</b> sirve,
<b>cómo</b> funciona (con números reales) y <b>qué entra y qué sale</b>. Muchas terminan con una sección
<b>«Cómo se conecta todo»</b>: una cadena de cajitas en la que cada una tiene la fórmula, la fórmula con los números de
verdad y lo que significa, para que se vea que la salida de un paso es exactamente la entrada del siguiente.</p>
{recuadro("El ejemplo que nos acompaña", f'''<p>En varios capítulos seguimos el mismo texto, elegido difícil a propósito:</p>
<div class="texto-cuento">{e(g["texto"])}</div>
<p>Tiene un nombre que el modelo nunca vio (<b>Zuzanna</b>), un pronombre que se refiere a ella (<b>She</b>) y palabras
poco habituales en cuentos infantiles (<i>shiny key</i>, <i>oak</i>). Así se ve dónde acierta, dónde falla y por qué.</p>''', "idea")}
<h2>Qué hace falta para seguirlo</h2>
<p>Nada más que curiosidad. Las fórmulas aparecen siempre acompañadas de los números concretos y de una frase en
llano. El código está en Python y se explica línea a línea; quien no quiera leerlo puede saltarlo sin perder el hilo.
Quien sí quiera ejecutarlo encontrará los comandos en cada capítulo y en el Apéndice A.</p>
<p>Un detalle de notación: en el texto los decimales llevan coma (98,9 %), como se escribe en español; en las cajitas y tablas que copian lo que imprime el código, llevan punto (0.0902), como los escribe Python.</p>
"""


def que_es(d, f):
    gen = d["generar"]
    p0 = gen["pasos"][0]
    ent = d["entrenamiento"]["entrenado"]["predicciones"]
    return "¿Qué es un modelo de lenguaje?", f"""
<p class="entradilla">Un modelo de lenguaje es un programa que, dado un texto, dice qué palabra es probable que venga
después. Nada más. Todo lo demás —escribir cuentos, contestar preguntas, conversar— sale de repetir eso muchas veces.</p>
{frase("Un modelo de lenguaje lee un texto y reparte un porcentaje entre todas las palabras que conoce según lo probable que sea cada una como siguiente; para escribir, elige una, la añade al texto y vuelve a empezar.")}
<h2>Adivinar la palabra siguiente</h2>
<p>Si lees «Once upon a time» (érase una vez), casi seguro que lo siguiente es una coma. Nuestro modelo, ya entrenado,
opina lo mismo: tras esas cuatro palabras reparte así sus porcentajes:</p>
{tabla(["palabra siguiente", "porcentaje"], [[f"<span class='mono'>{e(vis(w))}</span>", pc(p, 2)] for w, p, _ in p0["top"]], numericas=(1,))}
<p>Le da un {pc(p0["prob_elegido"])} a la coma. El resto se reparte entre las otras 9.999 palabras que conoce. Antes de
entrenar, en cambio, el mismo modelo no tenía ni idea: tras «Once upon a time, there was a little» sus favoritas eran
{", ".join(f"«{e(w.strip())}» ({pc(p, 2)})" for w, p in ent["antes"][:3])}, todas con casi el mismo porcentaje
(1 entre 10.000 = 0,01 %). Después de entrenar: {", ".join(f"«{e(w.strip())}» ({pc(p, 1)})" for w, p in ent["despues"][:3])}.
<b>Entrenar</b> es justo eso: ajustar el programa hasta que sus porcentajes se parezcan a lo que de verdad aparece en los textos.</p>
<h2>¿Por qué hay que entrenarlo?</h2>
<p>Nadie le escribe al modelo las reglas del idioma. No hay una lista que diga «después de <i>a little</i> suele venir
<i>girl</i>». El modelo tiene millones de números ajustables (los <b>parámetros</b>), que empiezan al azar; el entrenamiento
le enseña miles de trozos de texto real y, cada vez que se equivoca, mueve esos números un poquito en la dirección que le
habría hecho acertar. Después de muchas repeticiones, los números guardan lo que el modelo «sabe» del idioma.</p>
<p>Por eso un modelo entrenado con cuentos infantiles escribe cuentos infantiles, y uno entrenado con medicina hablaría
de medicina: aprende lo que hay en sus datos. En este proyecto usamos <b>TinyStories</b>, una colección de cuentos
sencillos en inglés pensada precisamente para que modelos muy pequeños puedan aprender a escribir con sentido.</p>
<h2>Escribir es repetir</h2>
<p>Para escribir, el modelo elige una palabra (normalmente con algo de azar, para no repetir siempre lo mismo), la pega
al final del texto y vuelve a preguntarse qué viene después. Así escribió este cuento nuestro modelo, tras 15 minutos
de entrenamiento:</p>
<div class="texto-cuento">{e(gen["textos"]["entrenado"][:420])}…</div>
<p>Y así escribía el mismo modelo antes de entrenar, con los números al azar:</p>
<div class="texto-cuento">{e(gen["textos"]["sin_entrenar"][:300])}…</div>
<p>El primer cuento mezcla nombres (Amy, Lily, Lucy) y pierde el hilo, pero tiene forma de cuento: frases, comas, un
problema y un final feliz. El segundo es una sopa de palabras. La diferencia son 702 pasos de entrenamiento.</p>
{recuadro("Lo que NO hace un modelo de lenguaje", '''<p>No busca en internet, no tiene una base de datos de frases y no
«entiende» como una persona. Solo calcula porcentajes con sus números. Que esos porcentajes produzcan textos con sentido
es lo sorprendente, y lo que este libro intenta explicar pieza a pieza.</p>''', "ojo")}
"""


def fabrica(d, f):
    g, tk = d["global"], d["global"]["tokenizador"]
    ev = d["evaluar"]["tabla"]["results"][-1]
    estaciones = [
        ("1 · Tokenizador", "texto → números", f"{tk['bytes_texto']} letras → {len(g['ids'])} números"),
        ("2 · Datos", "cuentos → lotes", f"{nf(d['datos_full']['tokens_antes'])} tokens → lotes de 32 × 128"),
        ("3 · Embedding", "número → vector", f"{len(g['ids'])} → {len(g['ids'])} × 128"),
        ("4 · 4 bloques", "atención + SwiGLU", "mismo tamaño, más información"),
        ("5 · Salida", "vector → porcentajes", "10.000 porcentajes por posición"),
        ("6 · Pérdida", "¿cuánto se equivocó?", f"→ {nf(g['modelo']['perdida_media'], 2)} con el texto de ejemplo"),
        ("7 · Aprender", "gradiente + AdamW", f"{nf(g['modelo']['total'])} números se mueven"),
        ("8 · Generar", "caché + filtros", "palabra a palabra"),
        ("9 · Evaluar", "perplejidad + examen", f"→ {nf(ev['perplexity'], 1)}"),
    ]
    caja = "".join(f'<div class="estacion"><b>{t}</b>{w}<span class="io">{io}</span></div>' for t, w, io in estaciones)
    return "La fábrica de un vistazo", f"""
<p class="entradilla">Antes de entrar en cada pieza, el mapa completo. Un texto entra por un lado y, nueve estaciones
después, tenemos un modelo que escribe y un número que dice lo bien que lo hace.</p>
{frase("El tokenizador parte el texto en piezas con número; el modelo convierte cada número en un vector, lo pasa por 4 bloques donde la atención trae información de las palabras anteriores y SwiGLU la procesa, y al final da un porcentaje a cada palabra posible; la pérdida mide el error y AdamW corrige los números para equivocarse menos; repetido cientos de veces, el modelo aprende; al generar elige palabra a palabra y al evaluar se mide con cuentos que nunca usó para aprender.")}
<div class="fabrica">{caja}</div>
<p>Las estaciones 1 a 6 ocurren <b>cada vez</b> que el modelo lee un texto. La 7 solo cuando <b>entrena</b>. La 8 y la 9 usan
el modelo ya entrenado. Cada una se construyó en su propio paso del proyecto, con sus pruebas automáticas, y cada una
tiene un capítulo en este libro.</p>
<h2>Los tamaños, en una tabla</h2>
<p>El modelo que entrenamos es diminuto comparado con los famosos (que tienen cientos de miles de millones de parámetros),
pero tiene exactamente las mismas piezas. Sus medidas:</p>
{tabla(["medida", "valor", "qué significa"], [
    ["vocabulario", "10.000", "piezas de texto distintas que conoce"],
    ["contexto", "128", "piezas que puede leer de una vez"],
    ["d_model", "128", "números del vector de cada pieza"],
    ["bloques", "4", "veces que se repite atención + SwiGLU"],
    ["cabezas", "4", "búsquedas de atención en paralelo"],
    ["d_ff", "384", "números dentro del taller SwiGLU"],
    ["parámetros", nf(g["modelo"]["total"]), "números que aprende"],
], numericas=(1,))}
"""


def _traza_fila(s):
    piezas = "".join(f"<span class=ficha>{e(p)}</span>" for p in s["piezas"])
    nota = "bytes sueltos" if not s["fusion"] else f"fusión {e(s['fusion'][0])}+{e(s['fusion'][1])} (rango {nf(s['rango'])}, la menor de {s['candidatas']} posibles)"
    return f"<tr><td>{piezas}</td><td class='nota'>{nota}</td></tr>"


def tokenizador(d, f):
    g, tk, b = d["global"], d["global"]["tokenizador"], d["bpe"]
    ids, tokens = g["ids"], g["tokens"]
    zpos = [i for i, t in enumerate(tokens) if t == " Z"]
    raras = {i + k for i in zpos for k in range(4)}
    rondas = "".join(f"<tr><td class='n'>{i + 1}</td><td>{' · '.join(f'<span class=mono>{e(c)}</span> ({n})' for c, n in r['candidatas'])}</td><td><b class='mono'>{e(r['ganadora'][0])}+{e(r['ganadora'][1])}</b></td></tr>" for i, r in enumerate(b["rondas"]))
    trazas = ""
    for word, steps in tk["trazas"].items():
        filas = "".join(_traza_fila(s) for s in steps)
        trazas += f"<h3>«{e(vis(word))}»</h3><table>{filas}</table>"
    return "El tokenizador: de letras a números", f"""
<p class="entradilla">Un ordenador no entiende letras; solo números. El tokenizador es el traductor: parte el texto en
piezas (los <b>tokens</b>) y le da a cada una un número fijo. Es la primera estación de la fábrica y la única que no
tiene nada de «inteligencia»: son reglas que se aprenden una vez contando.</p>
{frase("Se parte todo el texto en bytes, se cuenta qué pareja de piezas vecinas aparece más, se fusiona en una pieza nueva y se repite miles de veces; para tokenizar una frase, se aplican esas mismas fusiones en el mismo orden y cada pieza final se cambia por su número.")}
<h2>Por qué no letras ni palabras enteras</h2>
<p>Con <b>letras</b>, «girl» serían 4 números y los textos serían larguísimos: el modelo tendría que aprender a juntar letras
antes de aprender nada más. Con <b>palabras enteras</b>, cualquier palabra nueva («Zuzanna») sería imposible de escribir.
La solución, llamada <b>BPE</b> (<i>byte pair encoding</i>, codificación por pares de bytes), es intermedia: las palabras
frecuentes acaban siendo una sola pieza y las raras se escriben con trozos. Como se empieza desde los 256 bytes posibles,
<b>cualquier texto</b> se puede escribir.</p>
<h2>Byte: el punto de partida</h2>
<p>El ordenador guarda cada letra como uno o varios <b>bytes</b>, números del 0 al 255. La «g» es 103, la «i» 105, la «r» 114,
la «l» 108; el espacio, 32. Una «ñ» o unas comillas curvas ocupan 2 o 3 bytes. Esos 256 valores son las primeras 256 piezas
del vocabulario.</p>
<h2>Aprender las fusiones, con un ejemplo de juguete</h2>
<p>Tomemos el texto «{e(b["texto"])}». Primero se corta en «palabras» (con su espacio delante) y cada palabra en bytes.
Luego, en cada ronda, se cuentan todas las parejas de piezas vecinas y la más frecuente se fusiona. Esto es lo que hizo
el código real del proyecto, ronda a ronda (entre paréntesis, cuántas veces aparece cada pareja; «␣» es un espacio):</p>
<table><tr><th class="n">ronda</th><th>las 5 parejas más frecuentes</th><th>se fusiona</th></tr>{rondas}</table>
<p>Fíjate en que las fusiones se construyen unas sobre otras: primero «a+t» → «at», luego «t+h» → «th», y más adelante
pueden aparecer «th+e» → «the» o «c+at» → «cat». Al final de estas seis rondas, las palabras quedan así:
{", ".join(f"<span class='mono'>{e('·'.join(parts))}</span>" for _, parts, _ in b["palabras_finales"])}.</p>
<p>El tokenizador real hizo esto mismo con {nf(tk["corpus_bytes"])} bytes de cuentos ({nf(tk["cuentos"])} cuentos) y repitió
<b>{nf(tk["fusiones"])}</b> rondas. Sus primeras fusiones fueron
{", ".join(f"<span class='mono'>{e(a)}+{e(b2)}→{e(c)}</span>" for a, b2, c in tk["primeras_fusiones"][:8])}.
El vocabulario final tiene 256 bytes + 1 marca especial (<span class="mono">&lt;|endoftext|&gt;</span>, «fin de cuento») +
{nf(tk["fusiones"])} fusiones = <b>{nf(tk["vocab"])}</b> piezas.</p>
{codigo("src/llm/tokenizer/bpe.py", "learn_merges_naive", [
    "<code>words</code> es un diccionario: cada palabra (ya partida en piezas) con cuántas veces aparece.",
    "En cada ronda se recorren todas las palabras y, para cada pareja de piezas vecinas, se suma la frecuencia de la palabra.",
    "<code>pick_most_frequent_pair</code> elige la pareja que más aparece (si empatan, la mayor comparando bytes, para que el resultado sea siempre el mismo).",
    "Se apunta la fusión y se rehacen todas las palabras con esa pareja ya fusionada.",
    "Esta es la versión «de libro», fácil de leer. El proyecto usa además una versión incremental que solo recuenta las palabras afectadas y da exactamente el mismo resultado, pero mucho más rápido.",
])}
<h2>Tokenizar una frase</h2>
<p>Para convertir un texto nuevo en números se hacen tres cosas: (1) se corta en <b>pretokens</b> con una regla fija (la de
GPT-2): cada palabra con su espacio delante, los signos aparte; (2) en cada pretoken se aplican las fusiones aprendidas,
siempre la de <b>rango</b> más bajo primero (la que se aprendió antes); (3) cada pieza final se cambia por su número.</p>
<p>Así quedaron, fusión a fusión, tres palabras del texto de ejemplo (el rango es el número de orden de la fusión):</p>
{trazas}
<p>«girl» y «shiny» son palabras comunes y acaban en una sola pieza. «Zuzanna» no estaba entre las fusiones: se queda en
<b>4 piezas</b> (␣Z · u · z · anna). El texto completo, de {tk["bytes_texto"]} letras, queda en <b>{len(ids)} piezas</b>
(en naranja, las del nombre raro; debajo, su número):</p>
{fichas(tokens, ids, raras=raras)}
{codigo("src/llm/tokenizer/tokenizer.py", "Tokenizer.apply_merges", [
    "Mientras la palabra tenga más de una pieza, se miran sus parejas vecinas y se quedan las que están en la lista de fusiones aprendidas.",
    "De esas, se elige la de rango más bajo (la que se aprendió primero) y se fusiona. Es el mismo orden en que se aprendieron, así que se reproducen exactamente las piezas del entrenamiento.",
    "Cuando ninguna pareja está en la lista, se para.",
])}
<h2>Y de vuelta: de números a texto</h2>
<p>Decodificar es lo contrario y es trivial: cada número tiene sus bytes; se juntan y se leen como texto. Por eso
tokenizar y destokenizar devuelve el texto <b>idéntico</b>, letra por letra (es una de las pruebas automáticas del proyecto).
Los ficheros del tokenizador son dos: <span class="mono">vocab.json</span> (número → pieza) y <span class="mono">merges.txt</span>
(las fusiones, en orden). Usan el formato de GPT-2, que escribe el espacio como «Ġ».</p>
{codigo_libre("En la terminal", '''uv run python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt --vocab-size 10000 --out tokenizers/tinystories-10k
uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Once upon a time"   # → 427 437 259 396
uv run python -m llm.tokenizer decode --tokenizer tokenizers/tinystories-10k 427 437 259 396      # → Once upon a time''')}
"""


def datos(d, f):
    en, full = d["entrenamiento"], d["datos_full"]
    lote_e, lote_o = en["lote_entradas"][0], en["lote_objetivos"][0]
    return "Los datos: cuentos convertidos en números", f"""
<p class="entradilla">El modelo aprende de ejemplos. Antes de entrenar hay que convertir todos los cuentos en números una
sola vez, separar una parte para medir y preparar una forma rápida de sacar trozos al azar.</p>
{frase("Se tokenizan todos los cuentos, el 95 % se guarda para aprender y el 5 % (los últimos cuentos) para medir; al entrenar se sacan trozos al azar de 128 piezas y el objetivo de cada posición es la pieza siguiente.")}
<h2>Entrenamiento y validación</h2>
<p>Si medimos al modelo con los mismos cuentos con los que aprende, no sabremos si aprendió a escribir o si se los
memorizó. Por eso se aparta un 5 % de los cuentos que <b>nunca</b> se usa para aprender: la <b>validación</b>. Es como poner
un examen con preguntas que el alumno no ha visto. La separación se hace por cuentos completos (ningún cuento queda partido).</p>
<p>Con un ejemplo diminuto de tres cuentos, el código real deja los dos primeros para aprender ({en["cuentas_pequenas"][0]} piezas)
y el último para medir ({en["cuentas_pequenas"][1]} piezas):</p>
{fichas(en["train_pequeno"])}
{fichas(en["val_pequeno"])}
<p>Con el fichero de cuentos que usamos en las fases 1 a 4 salieron <b>{nf(en["tokens_train"])}</b> piezas para aprender y
<b>{nf(en["tokens_val"])}</b> para validar. Se guardan como enteros de 2 bytes (<span class="mono">uint16</span>): con
10.000 piezas caben de sobra y ocupan la mitad que con 4 bytes. Para la fase 3 preparamos el fichero completo de TinyStories:
{nf(full["bytes"])} bytes y {nf(full["cuentos"])} cuentos se convirtieron en <b>{nf(full["tokens"])}</b> piezas
({nf(full["tokens"] / full["tokens_antes"], 0)} veces más), en {full["medido"]["segundos"]} segundos con 4 procesos.</p>
<h2>Un lote: muchas preguntas a la vez</h2>
<p>Para entrenar se sacan <b>32 trozos</b> de 128 piezas seguidas, desde posiciones al azar. Cada trozo es en realidad 128
preguntas: en cada posición, «¿qué pieza viene después?». El objetivo es el mismo trozo corrido una posición. Un trozo real
(recortado a 8 piezas):</p>
{tabla(["", *range(1, 9)], [["entrada"] + [f"<span class=mono>{e(t)}</span>" for t in lote_e], ["objetivo"] + [f"<span class=mono>{e(t)}</span>" for t in lote_o]])}
{codigo("src/llm/training/data.py", "get_batch", [
    "Se eligen 32 posiciones de inicio al azar (con un generador propio, para que retomar un entrenamiento dé los mismos lotes).",
    "<code>window</code> son los índices de cada trozo: inicio, inicio+1, …, inicio+128 (una pieza más que el contexto).",
    "La entrada son las 128 primeras piezas de cada trozo y el objetivo, las 128 últimas: cada una es «la siguiente» de su posición.",
    "Los ficheros se abren sin cargarlos enteros en memoria (<i>memmap</i>): solo se leen los trozos que se usan.",
])}
"""


def vectores(d, f):
    g = d["global"]
    t = g["tokens"]
    filas = "".join(f"<tr><td class='mono'>{e(vis(t[i]))}</td><td>{vector(g['modelo']['embedding_primeros'][i][:8])}</td><td class='n'>{nf(g['modelo']['normas'][0][i], 1)}</td></tr>" for i in range(8))
    return "Vectores y Embedding: dar significado a cada número", f"""
<p class="entradilla">El número 473 no dice nada sobre la palabra «girl». Para que el modelo pueda calcular con ella, cada
número se convierte en una lista de 128 números —un <b>vector</b>— que el entrenamiento va llenando de significado.</p>
{frase("La tabla Embedding tiene una fila de 128 números por cada una de las 10.000 piezas; convertir un id en vector es leer su fila; al principio las filas son números al azar y el entrenamiento las ajusta para que piezas que se usan parecido tengan vectores parecidos.")}
<h2>Qué es un vector</h2>
<p>Un vector es simplemente una lista de números. Se puede imaginar como una flecha en un espacio de muchas dimensiones:
con 2 números sería una flecha en un plano; con 128, en un espacio de 128 dimensiones que no podemos dibujar pero sí calcular.
Dos vectores que apuntan en direcciones parecidas representan cosas parecidas.</p>
<h2>La tabla Embedding</h2>
<p>Es una tabla de 10.000 filas × 128 columnas: 1.280.000 números, más de un tercio de todo el modelo. Al crearse, se
rellenan con números al azar (de una campana de Gauss, recortada para que ninguno empiece enorme). Al entrenar, cada fila se
va moviendo. Estos son los 8 primeros números de las 8 primeras piezas del texto de ejemplo, ya entrenados (azul = positivo,
rojo = negativo; a la derecha, el tamaño total del vector):</p>
<table><tr><th>pieza</th><th>primeros 8 de 128 números</th><th class="n">‖x‖</th></tr>{filas}</table>
{codigo("src/llm/model/layers.py", "Embedding", [
    "El peso es una tabla de <code>num_embeddings × embedding_dim</code> (10.000 × 128) números al azar.",
    "<code>forward</code> solo indexa: el token 453 devuelve la fila 453. Funciona para un lote entero de una vez: (32, 128) números → (32, 128, 128).",
])}
{recuadro("Parámetro", "<p>Cada número que el modelo aprende es un <b>parámetro</b> (o <b>peso</b>). Este modelo tiene 3.413.120. Cuando se habla de un modelo «de 7.000 millones» se refiere a esto: cuántos números ajustables tiene.</p>", "idea")}
"""


def capas(d, f):
    c = d["modelo"]["conexion"]
    return "Las piezas básicas: Linear, RMSNorm, softmax y SwiGLU", f"""
<p class="entradilla">Con vectores ya se puede calcular. El modelo usa solo cuatro piezas básicas, una y otra vez. Las cuatro
están escritas a mano en el proyecto; un test automático vigila que no se use ninguna versión ya hecha de PyTorch.</p>
{frase("Linear multiplica el vector por una matriz de pesos (mezcla sus números); RMSNorm lo divide por su tamaño típico para que nada se dispare; softmax convierte puntuaciones en porcentajes que suman 100 %; y SwiGLU es un pequeño taller que agranda el vector, deja pasar unos números y frena otros, y lo devuelve a su tamaño.")}
<h2>Linear: mezclar números</h2>
<p>Una capa <b>Linear</b> tiene una matriz de pesos W. Cada número de la salida es una suma ponderada de todos los de la
entrada: <i>y</i><sub>i</sub> = Σ<sub>j</sub> W<sub>ij</sub> · <i>x</i><sub>j</sub>. Por ejemplo, con el modelo en miniatura
(vectores de 4 números) el primer número de la consulta de «time» es
{" + ".join(f"({c['n_1'][i]:.3f})·({c['W_Q_fila0'][i]:.3f})" for i in range(4))} = <b>{c['q'][0][0]:.4f}</b>.</p>
{codigo("src/llm/model/layers.py", "Linear", [
    "El peso tiene forma (salida, entrada) y empieza al azar con una desviación que depende del tamaño: así la «energía» de los vectores no se apaga ni se dispara al pasar por muchas capas.",
    "<code>inputs @ self.weight.T</code> es la multiplicación de matrices; funciona para lotes enteros a la vez. No hay sesgo (un número que se suma), como en los modelos tipo Llama.",
])}
<h2>RMSNorm: tamaño típico 1</h2>
<p>Después de sumar muchas correcciones, los vectores crecen. RMSNorm los devuelve a un tamaño típico de 1 antes de cada pieza:
divide cada número por la raíz de la media de los cuadrados. Con números reales del modelo en miniatura:
√(({c['x'][0]:.3f})² + ({c['x'][1]:.3f})² + {c['x'][2]:.3f}² + ({c['x'][3]:.3f})²)/4) = {c['rms_1']:.4f}, y el vector
{vector(c['x'], 2)} pasa a ser {vector(c['n_1'], 2)}. Después se multiplica por unos pesos aprendidos <i>g</i> (al principio, todos 1).</p>
{codigo("src/llm/model/layers.py", "RMSNorm.forward", [
    "Se pasa a 32 bits por dentro aunque la entrada venga en 16 (esto importará en la GPU, capítulo de la fase 3).",
    "<code>root_mean_square</code>: raíz de la media de los cuadrados de cada vector, más un número diminuto (ε) para no dividir nunca por cero.",
])}
<h2>softmax: de puntuaciones a porcentajes</h2>
<p>El modelo produce <b>puntuaciones</b> (números cualquiera, positivos o negativos). softmax las convierte en porcentajes:
<i>p</i><sub>i</sub> = e<sup><i>s</i><sub>i</sub></sup> / Σ<sub>j</sub> e<sup><i>s</i><sub>j</sub></sup>. La exponencial hace
todo positivo y exagera las diferencias; dividir por la suma hace que todo sume 100 %. Restar antes la puntuación máxima no
cambia el resultado (se cancela arriba y abajo) pero evita números gigantes como e<sup>1000</sup>.</p>
{codigo("src/llm/model/layers.py", "softmax", ["Restar el máximo, exponenciar, dividir por la suma. Tres líneas que el modelo usa en la atención y al final de todo."])}
<h2>SwiGLU: el taller de cada palabra</h2>
<p>Después de que la atención traiga información de otras palabras, cada palabra la «procesa» por su cuenta en SwiGLU:
dos capas Linear agrandan el vector a {nf(384)} números; a una se le aplica <b>SiLU</b> (deja pasar los positivos y apaga suavemente
los negativos: SiLU(<i>z</i>) = <i>z</i> / (1 + e<sup>−<i>z</i></sup>)) y la otra hace de <b>compuerta</b> que multiplica número a número;
una tercera capa Linear lo devuelve a 128. Con el modelo en miniatura: W₁n = {vector(c['w1_n'][:6], 2)} → SiLU →
{vector(c['silu'][:6], 2)}; multiplicado por W₃n = {vector(c['w3_n'][:6], 2)} da {vector(c['producto'][:6], 2)}.</p>
{codigo("src/llm/model/layers.py", "SwiGLU", [
    "<code>w1</code> y <code>w3</code> agrandan de d_model a d_ff; <code>w2</code> devuelve a d_model.",
    "<code>silu(self.w1(x)) * self.w3(x)</code>: la rama activada por la compuerta, número a número.",
    "Nadie decide «qué» procesa: las tres matrices empiezan al azar y el entrenamiento les da su función.",
])}
"""

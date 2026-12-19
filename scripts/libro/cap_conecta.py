"""«Las 18 cajitas»: la cadena girl → named con fórmula, números reales y significado (del libro anterior)."""

import math  # noqa: F401

from componentes import cadena, e, nf, pc, tabla, vis  # noqa: F401


def cajitas(d, f):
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

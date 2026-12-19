"""15 · cosine_learning_rate: subir durante el calentamiento y bajar en coseno."""

import math

from motor import Traza, barras, formula, num, vector

from llm.training.optimizer import cosine_learning_rate

MAX, MIN, WARM, TOTAL = 1e-3, 1e-4, 100, 800
PASOS = [0, 50, 100, 300, 450, 702, 800]


def construir() -> Traza:
    t = Traza(slug="learning-rate", archivo="src/llm/training/optimizer.py", funcion="cosine_learning_rate",
              ceja="Aprender · paso a paso", titulo="Cómo cambia el tamaño del paso al entrenar",
              intro_titulo="Pulsa «Siguiente» para calcular el learning rate en 7 momentos del entrenamiento",
              intro_texto=f"Los ajustes reales: sube durante {WARM} pasos hasta {MAX}, baja en forma de coseno hasta {MIN} en el paso {TOTAL}. Vemos qué camino sigue la función para cada paso.",
              efecto_titulo="Los pasos que vamos a calcular", leyenda=(("par", "el paso que se calcula"), ("fus", "ya calculado")),
              paneles=(("El learning rate de cada paso", "×1000 para leerlo mejor."), ("Las cuentas", "")),
              modo_bloque="Paso", modo_seccion="Tramo", secciones=("Calentamiento", "Coseno", "Al final"),
              descripcion="Vas a ver cómo el entrenamiento empieza con pasos pequeños, acelera y luego afina.")
    hechos = {}
    def panel(actual):
        return barras([{"etiqueta": f'<span class="pz peq {"par" if s == actual else ""}">paso {s}</span>', "valor": hechos.get(s, 0) * 1000, "texto": f"{hechos[s] * 1000:.3f}" if s in hechos else "", "cls": "cambia" if s == actual else ""} for s in PASOS], maximo=MAX * 1000)
    efecto = lambda a: vector([f"paso {s}" for s in PASOS], marcas={PASOS.index(a)}, nuevas={PASOS.index(s) for s in hechos})
    for s in PASOS:
        vs = lambda r="": [("Paso", "step", str(s)), ("Calentamiento", "warmup_steps", str(WARM)), ("Total", "total_steps", str(TOTAL)), ("Resultado", "return", r)]
        if s < WARM:
            lr = MAX * s / WARM
            t.paso("return max_learning_rate * step / warmup_steps", f"Paso {s}: calentando → {lr:.6f}", f"{s} &lt; {WARM}: está calentando. Sube en línea recta: {MAX} × {s} / {WARM} = {lr:.6f}. Al principio los pesos son aleatorios y sus gradientes poco fiables: mejor pasos pequeños.",
                   seccion=0, para="seccion" if s == 50 else "bloque", efecto=efecto(s), vars=vs(num(lr, 6)), paneles=(None, None), cambia=(True, True))
        elif s >= TOTAL:
            lr = MIN
            t.paso(("return min_learning_rate", 0), f"Paso {s}: al final → {lr}", f"{s} ≥ {TOTAL}: se acabó el programa, se queda en el mínimo.", seccion=2, para="seccion", efecto=efecto(s), vars=vs(num(lr, 6)), paneles=(None, None), cambia=(True, True))
        else:
            prog = (s - WARM) / (TOTAL - WARM)
            lr = MIN + 0.5 * (1 + math.cos(math.pi * prog)) * (MAX - MIN)
            t.paso("progress = (step - warmup_steps) / (total_steps - warmup_steps)", f"Paso {s}: progreso {prog:.3f}", f"Ya calentó. ¿Qué parte del tramo de bajada lleva? ({s} − {WARM}) / ({TOTAL} − {WARM}) = {prog:.3f}.",
                   seccion=1, efecto=efecto(s), vars=vs(), paneles=(None, None), cambia=(False, True))
            t.paso("return min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress))", f"Paso {s}: coseno → {lr:.6f}",
                   f"{MIN} + ½ · (1 + cos(π · {prog:.3f})) · ({MAX} − {MIN}) = {lr:.6f}. El coseno baja despacio al principio, rápido en medio y despacio al final.",
                   seccion=1, para="seccion" if s == 702 else "bloque", efecto=efecto(s), vars=vs(num(lr, 6)), paneles=(None, None), cambia=(True, True))
        assert abs(lr - cosine_learning_rate(s, MAX, MIN, WARM, TOTAL)) < 1e-12, "no coincide con cosine_learning_rate"
        hechos[s] = lr
        # rellenar los paneles de los pasos recién añadidos con el estado actualizado
        for ev in t.eventos:
            if ev["paneles"][0] is None:
                ev["paneles"] = [panel(s), formula(f"lr(paso {s}) = <b>{lr:.6f}</b>")]
    return t

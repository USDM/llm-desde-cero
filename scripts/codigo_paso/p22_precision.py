"""22 · pick_precision: 32 o 16 bits según dónde se calcule."""

from unittest import mock

import torch
from motor import Traza, piezas

from llm.device import pick_precision

CASOS = [("En casa: CPU y «auto»", "cpu", "auto", None),
         ("GPU con bf16 y «auto»", "cuda", "auto", True),
         ("GPU vieja (sin bf16) y «bf16»", "cuda", "bf16", False)]


def construir() -> Traza:
    t = Traza(slug="precision", archivo="src/llm/device.py", funcion="pick_precision",
              ceja="La GPU · paso a paso", titulo="Cómo se elige entre 32 y 16 bits",
              intro_titulo="Pulsa «Siguiente» para ver tres casos: la CPU de casa, una GPU moderna y una vieja",
              intro_texto="bfloat16 (16 bits) multiplica varias veces más rápido en una GPU moderna, con el mismo rango que float32. Esta función decide cuál usar y avisa si se pide algo imposible.",
              efecto_titulo="Los tres casos", leyenda=(("par", "el caso que se mira"), ("fus", "ya resuelto")),
              paneles=(("Lo que decide", "Caso a caso."), ("", "")),
              modo_bloque="Paso", modo_seccion="Caso", secciones=[c[0] for c in CASOS],
              descripcion="Vas a ver cómo el mismo código elige la precisión en casa y en la GPU alquilada.")
    resultados = []
    ef = lambda k: piezas([c[0] for c in CASOS], ["par" if j == k else ("fus" if j < k else "") for j in range(len(CASOS))], peq=False)
    pan = lambda: "".join(f'<div class="fila-p {"ahora" if i == len(resultados) - 1 else "hecha"}"><span class="marca">{"▸" if i == len(resultados) - 1 else "✓"}</span><span>{r}</span><span class="n"></span></div>' for i, r in enumerate(resultados))
    for k, (titulo, dev, nombre, bf16) in enumerate(CASOS):
        device = torch.device(dev)
        vs = lambda n: [("Dispositivo", "device", dev), ("Pedido", "name", n), ("¿Soporta bf16?", "is_bf16_supported", "—" if bf16 is None else ("sí" if bf16 else "no"))]
        with mock.patch.object(torch.cuda, "is_bf16_supported", lambda *a, **kw: bool(bf16)):
            n = nombre
            if n == "auto":
                n = "bf16" if dev == "cuda" and bf16 else "fp32"
                t.paso('name = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"', f"«auto» → {n}",
                       "En la CPU, fp32: los números de siempre, idénticos a antes de la fase 3." if dev == "cpu" else "Es una GPU y soporta bf16: las multiplicaciones irán en 16 bits, varias veces más rápido.",
                       seccion=k, efecto=ef(k), vars=vs(n), paneles=(pan() or '<div class="vacio">—</div>',))
            t.paso("if name not in PRECISIONS:", f"¿«{n}» existe? Sí", "Solo valen auto, fp32 y bf16; cualquier otra cosa da un error claro.", seccion=k, efecto=ef(k), vars=vs(n), paneles=(pan() or '<div class="vacio">—</div>',))
            if n == "bf16" and dev == "cuda" and not bf16:
                resultados.append(f"<b>{titulo}</b>: error «Esta GPU no soporta bfloat16: usa --precision fp32»")
                try:
                    pick_precision(nombre, device)
                    raise AssertionError("debería haber fallado")
                except ValueError as error:
                    assert "fp32" in str(error)
                t.paso('raise ValueError("Esta GPU no soporta bfloat16', "Error claro antes de gastar", "Pedir bf16 en una GPU que no lo tiene (por ejemplo una T4) avisaría al empezar, sugiriendo fp32, en vez de fallar a mitad del entrenamiento.",
                       seccion=k, para="seccion", efecto=ef(k), vars=vs(n), paneles=(pan(),), cambia=(True, False))
            else:
                dtype = pick_precision(nombre, device)
                resultados.append(f"<b>{titulo}</b>: {str(dtype).replace('torch.', '')}")
                t.paso("return PRECISIONS[name]", f"Devuelve {str(dtype).replace('torch.', '')}", f"El bucle de entrenamiento usará {str(dtype).replace('torch.', '')} dentro de autocast.",
                       seccion=k, para="seccion", efecto=ef(k), vars=vs(n), paneles=(pan(),), cambia=(True, False))
    return t

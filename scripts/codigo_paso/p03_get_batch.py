"""3 · get_batch: sacar trozos al azar de los cuentos y su objetivo (la pieza siguiente)."""

import numpy as np
import torch
from motor import Traza, lista, piezas, vector

from llm.tokenizer import Tokenizer
from llm.training.data import get_batch, load_tokens

LOTE, CONTEXTO, N = 2, 8, 40


def construir() -> Traza:
    tok = Tokenizer.from_dir("tokenizers/tinystories-10k")
    tokens = np.asarray(load_tokens("data/tinystories-valid/train.npy")[:N])
    ver = lambda i: tok.vocab[int(i)].decode("utf-8", errors="replace")
    t = Traza(slug="get-batch", archivo="src/llm/training/data.py", funcion="get_batch",
              ceja="Los datos · paso a paso", titulo="Cómo se saca un lote para entrenar",
              intro_titulo="Pulsa «Siguiente» para sacar un lote de 2 trozos",
              intro_texto=f"Usamos las primeras {N} piezas de los cuentos de entrenamiento. La función elige al azar dónde empieza cada trozo y prepara, para cada posición, la pieza que debería venir después.",
              efecto_titulo=f"Las primeras {N} piezas de los cuentos de entrenamiento", leyenda=(("par", "el trozo que se toma"), ("fus", "el objetivo")),
              paneles=(("Las entradas (inputs)", "Lo que el modelo lee: 8 piezas por trozo."), ("Los objetivos (targets)", "Lo que debería predecir en cada posición: la pieza siguiente.")),
              modo_bloque="Trozo", modo_seccion="Etapa", secciones=("Comprobar", "Elegir inicios", "Recortar", "Separar"),
              descripcion="Vas a ver cómo el entrenamiento saca trozos de texto al azar y prepara sus respuestas.")
    gen = torch.Generator().manual_seed(0)
    esperado_x, esperado_y = get_batch(tokens, LOTE, CONTEXTO, torch.Generator().manual_seed(0))

    def tira(marcadas=(), objetivo=()):
        cls = ["par" if i in marcadas else ("fus" if i in objetivo else "") for i in range(N)]
        return piezas([ver(x) for x in tokens], cls) + f'<div class="nota">posiciones 0 a {N - 1} · {N} piezas</div>'

    vacio_p = ('<div class="vacio">Todavía no hay trozos.</div>', '<div class="vacio">Todavía no hay objetivos.</div>')
    t.paso("if len(tokens) <= context_length:", f"¿Hay más de {CONTEXTO} piezas? Sí, {N}",
           f"Para sacar un trozo de {CONTEXTO} piezas más su objetivo hacen falta al menos {CONTEXTO + 1}. Hay {N}: sigue.",
           fase="Comprobar", seccion=0, para="seccion", efecto=tira(), vars=[("Piezas", "len(tokens)", str(N)), ("Lote", "batch_size", str(LOTE)), ("Contexto", "context_length", str(CONTEXTO)), ("Inicios", "starts", "")], paneles=vacio_p)
    starts = torch.randint(0, N - CONTEXTO, (LOTE,), generator=gen).numpy()
    t.paso("starts = torch.randint(", f"Elige dónde empieza cada trozo: {', '.join(map(str, starts))}",
           f"Lanza {LOTE} números al azar entre 0 y {N - CONTEXTO - 1} (así cabe siempre el trozo entero y su objetivo). Con la semilla del entrenamiento, retomar da los mismos lotes.",
           fase="Elegir inicios", seccion=1, para="seccion", efecto=tira(marcadas={int(s) for s in starts}), vars=[("Piezas", "len(tokens)", str(N)), ("Lote", "batch_size", str(LOTE)), ("Contexto", "context_length", str(CONTEXTO)), ("Inicios", "starts", vector(starts.tolist()))], paneles=vacio_p)
    window = starts[:, None] + np.arange(CONTEXTO + 1)
    for b in range(LOTE):
        t.paso("window = starts[:, None] + np.arange(context_length + 1)", f"Trozo {b + 1}: posiciones {window[b][0]} a {window[b][-1]}",
               f"Desde el inicio {starts[b]} se cuentan {CONTEXTO + 1} posiciones seguidas: {CONTEXTO} para leer y 1 más para el último objetivo.",
               fase="Recortar", seccion=2, para="bloque", efecto=tira(marcadas=set(window[b].tolist())),
               vars=[("Piezas", "len(tokens)", str(N)), ("Lote", "batch_size", str(LOTE)), ("Contexto", "context_length", str(CONTEXTO)), ("Inicios", "starts", vector(starts.tolist(), marcas={b}))],
               paneles=(lista([{"html": vector(window[k].tolist()), "n": f"trozo {k + 1}", "estado": "ahora" if k == b else ("hecha" if k < b else "pend")} for k in range(LOTE)]), vacio_p[1]), cambia=(True, False))
    chunks = torch.from_numpy(tokens[window].astype(np.int64))
    filas = lambda m, marca=None: lista([{"html": piezas([ver(x) for x in m[k]], ["fus" if marca == "y" else "par"] * len(m[k])), "n": f"trozo {k + 1}"} for k in range(LOTE)])
    t.paso("chunks = torch.from_numpy(", "Copia esas piezas en una tabla", f"Lee las piezas de esas posiciones: una tabla de {LOTE} × {CONTEXTO + 1} números, convertidos a enteros de 64 bits (lo que necesita el modelo).",
           fase="Recortar", seccion=2, para="seccion", efecto=tira(marcadas=set(window.flatten().tolist())), vars=[("Piezas", "len(tokens)", str(N)), ("Lote", "batch_size", str(LOTE)), ("Contexto", "context_length", str(CONTEXTO)), ("Inicios", "starts", vector(starts.tolist()))],
           paneles=(filas(chunks.numpy()), vacio_p[1]), cambia=(True, False))
    x, y = chunks[:, :-1], chunks[:, 1:]
    assert torch.equal(x, esperado_x) and torch.equal(y, esperado_y), "no coincide con get_batch"
    pares = " · ".join(f"«{ver(a)}» → «{ver(b)}»" for a, b in zip(x[0][:3], y[0][:3]))
    t.paso("return chunks[:, :-1], chunks[:, 1:]", "Separa entrada y objetivo",
           f"La entrada son las {CONTEXTO} primeras piezas de cada trozo; el objetivo, las {CONTEXTO} últimas: cada una es «la siguiente» de su posición ({pares}…). {LOTE} trozos × {CONTEXTO} = {LOTE * CONTEXTO} preguntas con respuesta.",
           fase="Separar", seccion=3, para="seccion", efecto=tira(marcadas=set(window[:, :-1].flatten().tolist()), objetivo=set(window[:, -1].tolist())),
           vars=[("Piezas", "len(tokens)", str(N)), ("Lote", "batch_size", str(LOTE)), ("Contexto", "context_length", str(CONTEXTO)), ("Inicios", "starts", vector(starts.tolist()))],
           paneles=(filas(x.numpy()), filas(y.numpy(), "y")), cambia=(True, True))
    return t

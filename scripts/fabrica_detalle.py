"""Los números de la capa «Con detalle» de docs/visual/global.html: intermedios reales y ejemplos de juguete.

Todo sale del modelo REAL de runs/tiny (el mismo que usa fabrica_global.py) y se comprueba con `assert`
contra las funciones del repositorio: si una fórmula de la página no coincidiera con el código, este
script fallaría. Los ejemplos de juguete también se calculan aquí, y se comprueba que lo que se escribe
redondeado en la página es lo que da la calculadora.

Uso:  uv run python scripts/fabrica_detalle.py
"""

import math

import numpy as np
import torch
from einops import rearrange

from fabrica_global import RUN_DIR, GENERATION, compute as compute_global
from llm.generate import load_trained_model
from llm.model.generation import choose_next_token, filter_logits
from llm.model.layers import silu, softmax
from llm.model.transformer import GenerationCache
from llm.tokenizer.bpe import _GPT2_PRETOKENIZE_REGEX, pretokenize
from llm.training.optimizer import cosine_learning_rate


def r(x, d=4):
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [r(v, d) for v in x]
    return round(float(x), d)


def igual_redondeado(exacto: float, escrito: str, decimales: int) -> None:
    """Lo que la página escribe (con coma) es el valor exacto redondeado."""
    assert f"{exacto:.{decimales}f}".replace(".", ",") == escrito, (exacto, escrito)


# ───────────────────────────── ejemplos de juguete ─────────────────────────────
def juguetes() -> dict:
    J = {}

    # 4a · atención: el ejemplo de la maqueta, tal cual.
    q = np.array([1.0, 2.0])
    claves = {"␣a": [1, 0], "␣girl": [1, 1.5], "␣named": [2, 0.5], "␣Z": [3, 1]}
    valores = {"␣a": [0, 1], "␣girl": [1, 0], "␣named": [0, 0]}
    puntos = {w: float(q @ np.array(k)) for w, k in claves.items()}
    escaladas = {w: s / math.sqrt(2) for w, s in puntos.items()}
    visibles = ["␣a", "␣girl", "␣named"]
    exps = {w: math.exp(escaladas[w]) for w in visibles}
    suma = sum(exps.values())
    pct = {w: exps[w] / suma for w in visibles}
    salida = sum(pct[w] * np.array(valores[w], dtype=float) for w in visibles)
    assert [puntos[w] for w in claves] == [1, 4, 3, 5]
    for w, txt in zip(claves, ["0,71", "2,83", "2,12", "3,54"]):
        igual_redondeado(escaladas[w], txt, 2)
    for w, txt in zip(visibles, ["2,03", "16,92", "8,34"]):
        igual_redondeado(exps[w], txt, 2)
    igual_redondeado(suma, "27,29", 2)
    assert [round(pct[w] * 100) for w in visibles] == [7, 62, 31]
    igual_redondeado(salida[0], "0,62", 2), igual_redondeado(salida[1], "0,07", 2)
    J["atencion"] = {"puntos": puntos, "escaladas": escaladas, "exps": exps, "suma": suma, "pct": pct, "salida": salida.tolist()}

    # 4b · RMSNorm, suma residual y SwiGLU con listas de 2 números.
    x = torch.tensor([3.0, 4.0])
    media2 = x.pow(2).mean().item()
    rms = math.sqrt(media2)
    n = x / rms
    igual_redondeado(media2, "12,50", 2), igual_redondeado(rms, "3,54", 2)
    igual_redondeado(n[0].item(), "0,85", 2), igual_redondeado(n[1].item(), "1,13", 2)
    atencion_juguete = torch.tensor([0.5, -0.5])
    h = x + atencion_juguete
    n2 = h / math.sqrt(h.pow(2).mean().item())
    assert torch.allclose(n2, torch.tensor([1.0, 1.0]))
    W1 = torch.tensor([[1.0, 1.0], [-1.0, 0.0]])
    W3 = torch.tensor([[0.5, 0.0], [1.0, 1.0]])
    W2 = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    a = W1 @ n2
    act = silu(a)
    puerta = W3 @ n2
    prod = act * puerta
    f = W2 @ prod
    y = h + f
    assert a.tolist() == [2.0, -1.0] and puerta.tolist() == [0.5, 2.0]
    igual_redondeado(act[0].item(), "1,76", 2), igual_redondeado(act[1].item(), "-0,27", 2)
    igual_redondeado(prod[0].item(), "0,88", 2), igual_redondeado(prod[1].item(), "-0,54", 2)
    igual_redondeado(f[1].item(), "0,34", 2)
    igual_redondeado(y[0].item(), "4,38", 2), igual_redondeado(y[1].item(), "3,84", 2)
    J["bloque"] = {"x": x.tolist(), "media2": media2, "rms": rms, "n": n.tolist(), "h": h.tolist(), "a": a.tolist(), "act": act.tolist(),
                   "puerta": puerta.tolist(), "prod": prod.tolist(), "f": f.tolist(), "y": y.tolist()}

    # 5 · puntuaciones y softmax: z por las filas de la capa de salida.
    z = torch.tensor([1.0, 2.0])
    U = {"␣named": [1.0, 0.5], "␣called": [1.0, 0.0], "␣was": [0.0, 0.0]}
    s = {w: float(z @ torch.tensor(u)) for w, u in U.items()}
    assert list(s.values()) == [2.0, 1.0, 0.0]
    e = {w: math.exp(v) for w, v in s.items()}
    tot = sum(e.values())
    p = {w: e[w] / tot for w in U}
    for w, txt in zip(U, ["7,39", "2,72", "1,00"]):
        igual_redondeado(e[w], txt, 2)
    igual_redondeado(tot, "11,11", 2)
    for w, txt in zip(U, ["66,5", "24,5", "9,0"]):
        igual_redondeado(p[w] * 100, txt, 1)
    assert torch.allclose(softmax(torch.tensor(list(s.values())), dim=-1), torch.tensor(list(p.values())))
    J["salida"] = {"s": s, "e": e, "suma": tot, "p": p}

    # 6 · la nota: −ln del porcentaje de la correcta, y la media.
    l1, l2 = -math.log(0.665), -math.log(0.090)
    igual_redondeado(l1, "0,41", 2), igual_redondeado(l2, "2,41", 2), igual_redondeado((l1 + l2) / 2, "1,41", 2)
    J["nota"] = {"l1": l1, "l2": l2, "media": (l1 + l2) / 2}

    # 7a · recorte y un paso de AdamW (t = 1) para un solo número.
    g = np.array([3.0, 4.0])
    norma = float(np.sqrt((g ** 2).sum()))
    escala = min(1.0, 1.0 / (norma + 1e-6))
    gc = g * escala
    assert norma == 5.0
    igual_redondeado(gc[0], "0,60", 2), igual_redondeado(gc[1], "0,80", 2)
    w, lr, lam, b1, b2, eps = 0.5, 0.1, 0.1, 0.9, 0.95, 1e-8
    w_dec = w * (1 - lr * lam)
    m = (1 - b1) * gc[0]
    v = (1 - b2) * gc[0] ** 2
    m_hat, v_hat = m / (1 - b1), v / (1 - b2)
    paso = lr / (1 - b1) * m / (math.sqrt(v) / math.sqrt(1 - b2) + eps)
    w_nuevo = w_dec - paso
    igual_redondeado(w_dec, "0,495", 3), igual_redondeado(m, "0,060", 3), igual_redondeado(v, "0,018", 3)
    igual_redondeado(m_hat, "0,60", 2), igual_redondeado(v_hat, "0,36", 2), igual_redondeado(paso, "0,100", 3), igual_redondeado(w_nuevo, "0,395", 3)
    # La misma cuenta con la clase AdamW del repositorio.
    from llm.training.optimizer import AdamW
    peso = torch.nn.Parameter(torch.tensor([w]))
    opt = AdamW([peso], learning_rate=lr, betas=(b1, b2), eps=eps, weight_decay=lam)
    peso.grad = torch.tensor([gc[0]], dtype=torch.float32)
    opt.step()
    assert math.isclose(peso.item(), w_nuevo, rel_tol=1e-5)
    J["adamw"] = {"norma": norma, "escala": escala, "gc": gc.tolist(), "w_dec": w_dec, "m": m, "v": v, "m_hat": m_hat, "v_hat": v_hat, "paso": paso, "w": w_nuevo}

    # 7b · learning rate en dos pasos inventados (con los ajustes reales del entrenamiento).
    lr50 = cosine_learning_rate(50, 1e-3, 1e-4, 100, 800)
    lr450 = cosine_learning_rate(450, 1e-3, 1e-4, 100, 800)
    assert math.isclose(lr50, 0.0005) and math.isclose(lr450, 0.00055)
    J["lr"] = {"50": lr50, "450": lr450}

    # 8 · temperatura, top-k, top-p y el azar.
    s = torch.tensor([2.0, 1.0, 0.0, -1.0])
    T = 0.5
    esc = s / T
    k_filtro = filter_logits(esc, top_k=3)
    e3 = torch.exp(esc[:3])
    p3 = e3 / e3.sum()
    filtrado = filter_logits(esc, top_k=3, top_p=0.9)
    p_fin = softmax(filtrado, dim=-1)
    igual_redondeado(e3[0].item(), "54,60", 2), igual_redondeado(e3[1].item(), "7,39", 2), igual_redondeado(e3.sum().item(), "62,99", 2)
    igual_redondeado(p3[0].item() * 100, "86,7", 1), igual_redondeado(p3[1].item() * 100, "11,7", 1), igual_redondeado(p3[2].item() * 100, "1,6", 1)
    igual_redondeado(p_fin[0].item() * 100, "88,1", 1), igual_redondeado(p_fin[1].item() * 100, "11,9", 1)
    assert torch.isinf(k_filtro[3]) and torch.isinf(filtrado[2]) and torch.isfinite(filtrado[1])
    # u = 0,95 cae en el tramo de la segunda palabra (acumulado 0,881 → 1).
    acumulado = p_fin.cumsum(0)
    assert int(torch.searchsorted(acumulado, torch.tensor([0.95]))) == 1
    J["generar"] = {"esc": esc.tolist(), "p3": p3.tolist(), "p_fin": p_fin[:2].tolist()}

    # 9 · perplejidad.
    igual_redondeado(math.exp(1.0), "2,72", 2)
    igual_redondeado(-math.log(0.25), "1,386", 3), igual_redondeado(math.exp(1.386), "4,00", 2)
    return J


# ───────────────────────────── con tus números ─────────────────────────────
def reales(d: dict) -> dict:
    model, tokenizer, step = load_trained_model(RUN_DIR, None)
    cfg = model.config
    ids, tokens = d["ids"], d["tokens"]
    R = {}
    t = torch.tensor([ids])
    girl, named = tokens.index(" girl"), tokens.index(" named")

    # 1 · tokenizador
    pre = pretokenize(d["texto"])
    piezas_por_palabra = [len(tokenizer.apply_merges(tuple(bytes([b]) for b in p.encode()))) for p in pre]
    assert sum(piezas_por_palabra) == len(ids)
    R["tokenizador"] = {"patron": _GPT2_PRETOKENIZE_REGEX.pattern, "una_pieza": sum(1 for k in piezas_por_palabra if k == 1),
                        "varias": [(p, k) for p, k in zip(pre, piezas_por_palabra) if k > 1]}
    assert tokenizer.decode(ids) == d["texto"]

    # 2 · datos
    total = d["datos"]["train"] + d["datos"]["val"]
    R["datos"] = {"total": total, "pct_val": d["datos"]["val"] / total, "inicios": d["datos"]["train"] - cfg.context_length,
                  "preguntas_lote": 32 * cfg.context_length, "vistas": 32 * cfg.context_length * step}

    with torch.no_grad():
        # 3 · embedding
        E = model.token_embeddings.weight
        assert E.shape == (cfg.vocab_size, cfg.d_model)
        x_all = model.token_embeddings(t)[0]
        assert torch.equal(x_all[girl], E[ids[girl]])
        R["embedding"] = {"forma": list(E.shape), "fila": ids[girl], "x": r(E[ids[girl]][:4], 3), "norma": r(E[ids[girl]].norm(), 2)}

        # 4 · atención: fila de «␣named», bloque 2 (índice 1), cabeza 2
        hidden = x_all[None]
        corrientes = [hidden]
        for block in model.layers:
            hidden = block(hidden)
            corrientes.append(hidden)
        B, H = 1, 2
        block = model.layers[B]
        att = block.attention
        entra = corrientes[B]
        n = block.attention_norm(entra)
        dh = cfg.d_model // cfg.num_heads
        split = lambda m: rearrange(m, "b s (h d) -> b h s d", h=cfg.num_heads)
        Q, K, V = split(att.q_proj(n)), split(att.k_proj(n)), split(att.v_proj(n))
        pos = torch.arange(len(ids))
        Qr, Kr = att.rope(Q, pos), att.rope(K, pos)
        q, k, v = Qr[0, H, named], Kr[0, H, : named + 1], V[0, H, : named + 1]
        puntos = k @ q
        escaladas = puntos / math.sqrt(dh)
        a = softmax(escaladas, dim=-1)
        assert math.isclose(dh, 32) and att.q_proj.weight.shape == (cfg.d_model, cfg.d_model)
        assert abs(a[girl].item() - d["modelo"]["atencion"][B][H][named][girl]) < 1e-3
        salida = a @ v
        mezcla = rearrange(torch.einsum("bhqk,bhkd->bhqd", softmax((Qr @ Kr.transpose(-2, -1) / math.sqrt(dh)).masked_fill(
            ~torch.ones(len(ids), len(ids), dtype=torch.bool).tril(), float("-inf")), dim=-1), V), "b h s d -> b s (h d)")
        assert torch.allclose(mezcla[0, named, H * dh:(H + 1) * dh], salida, atol=1e-5)
        correccion = att.output_proj(mezcla)
        assert torch.allclose(correccion, att(n), atol=1e-5)
        # RoPE: ángulo de la primera y la última pareja en la posición de «␣named»
        frec = cfg.rope_theta ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
        sin_rope = (K[0, H, : named + 1] @ Q[0, H, named]) / math.sqrt(dh)
        R["atencion"] = {
            "i": named, "palabras": tokens[: named + 1], "q": r(q[:3], 3), "q_norma": r(q.norm(), 2), "k_girl": r(k[girl][:3], 3),
            "puntos": r(puntos, 2), "escaladas": r(escaladas, 2), "pct": r(a, 3), "sin_rope": r(sin_rope, 2),
            "pct_sin_rope": r(softmax(sin_rope, dim=-1), 3),
            "v_girl": r(v[girl][:3], 3), "salida": r(salida[:3], 3), "salida_norma": r(salida.norm(), 2),
            "correccion_norma": r(correccion[0, named].norm(), 2), "entra_norma": r(entra[0, named].norm(), 2),
            "angulo_1": r(named * frec[0], 3), "angulo_ult": r(named * frec[-1], 5), "frec_ult": r(frec[-1], 6),
            "w_por_bloque": 4 * cfg.d_model ** 2, "enmascaradas": len(ids) - (named + 1),
        }

        # 4b · bloque 1 para «␣girl»: RMSNorm → atención → suma → RMSNorm → SwiGLU → suma
        b0 = model.layers[0]
        x = corrientes[0][0, girl]
        media2 = x.pow(2).mean()
        rms = torch.sqrt(media2 + b0.attention_norm.eps)
        n1 = b0.attention_norm(x)
        assert torch.allclose(n1, x / rms * b0.attention_norm.weight, atol=1e-6)
        att_corr = b0.attention(b0.attention_norm(corrientes[0]))[0, girl]
        h = x + att_corr
        n2 = b0.feed_forward_norm(h)
        ff = b0.feed_forward
        a1 = ff.w1(n2)
        act = silu(a1)
        gate = ff.w3(n2)
        f = ff.w2(act * gate)
        y = h + f
        assert torch.allclose(y, corrientes[1][0, girl], atol=1e-5)
        R["bloque"] = {"x": r(x[:3], 3), "media2": r(media2, 4), "rms": r(rms, 4), "g": r(b0.attention_norm.weight[:3], 3), "n": r(n1[:3], 3),
                       "att": r(att_corr[:3], 3), "h": r(h[:3], 3), "a1": r(a1[:3], 3), "act": r(act[:3], 3), "gate": r(gate[:3], 3),
                       "f": r(f[:3], 3), "y": r(y[:3], 3), "norma_x": r(x.norm(), 2), "norma_att": r(att_corr.norm(), 2),
                       "norma_h": r(h.norm(), 2), "norma_f": r(f.norm(), 2), "norma_y": r(y.norm(), 2),
                       "d_ff": cfg.d_ff, "positivos": int((a1 > 0).sum()), "params_swiglu": 3 * cfg.d_model * cfg.d_ff}

        # 4c / 5 · capa de salida para «␣girl»
        zf = model.final_norm(corrientes[-1][0, girl])
        U = model.output_layer.weight
        logits = model.output_layer(zf)
        assert U.shape == (cfg.vocab_size, cfg.d_model) and U.data_ptr() != E.data_ptr()
        top = logits.topk(3)
        lse = torch.logsumexp(logits, 0)
        p = softmax(logits, dim=-1)
        assert math.isclose(p[ids[girl + 1]].item(), math.exp(logits[ids[girl + 1]].item() - lse.item()), rel_tol=1e-4)
        R["salida"] = {"z": r(zf[:3], 3), "top": [(tokenizer.vocab[int(i)].decode("utf-8", "replace"), r(s, 3), r(p[int(i)], 4)) for s, i in zip(top.values, top.indices)],
                       "lse": r(lse, 4), "min": r(logits.min(), 2), "suma_p": r(p.sum(), 4), "logit_named": r(logits[ids[girl + 1]], 4)}
        # lente: la misma capa de salida aplicada tras cada bloque a «␣named»
        R["lente"] = [r(model.output_layer(model.final_norm(c[0, named])).max(), 2) for c in corrientes]

    # 7 · learning rate real
    s = {"max": 1e-3, "min": 1e-4, "warm": 100, "total": 800}
    R["lr"] = {str(paso): cosine_learning_rate(paso, s["max"], s["min"], s["warm"], s["total"]) for paso in (1, 50, 100, 400, 702)}

    # 8 · primera palabra que se genera: puntuaciones, ÷T, filtros, azar
    g = GENERATION
    with torch.no_grad():
        ultimo = model(t)[0, -1]
    esc = ultimo / g["temperatura"]
    solo_k = filter_logits(esc, g["top_k"])
    filtrado = filter_logits(esc, g["top_k"], g["top_p"])
    pf = softmax(filtrado, dim=-1)
    gen = torch.Generator().manual_seed(g["semilla"])
    u = torch.rand(1, generator=gen).item()
    elegido = choose_next_token(ultimo, g["temperatura"], torch.Generator().manual_seed(g["semilla"]), g["top_k"], g["top_p"])
    orden = torch.nonzero(torch.isfinite(filtrado)).flatten()  # en el orden del vocabulario, como el código (cumsum sobre todos los ids)
    acum = pf[orden].cumsum(0)
    show = lambda i: tokenizer.vocab[int(i)].decode("utf-8", "replace")
    top5 = ultimo.topk(5)
    p_sin_t = softmax(ultimo, dim=-1)
    R["generar"] = {
        "top": [(show(i), r(s_, 3), r(s_ / g["temperatura"], 3), r(p_sin_t[int(i)], 3), r(pf[int(i)], 3)) for s_, i in zip(top5.values, top5.indices)],
        "quedan_k": int(torch.isfinite(solo_k).sum()), "quedan_p": int(torch.isfinite(filtrado).sum()), "u": r(u, 4),
        "elegida": show(elegido), "acumulado": [(show(i), int(i), r(c, 3)) for i, c in zip(orden, acum)],
        "por_palabra": cfg.num_layers * 2 * cfg.d_model, "guardadas_fin": len(ids) + g["tokens"] - 1,
    }
    assert R["generar"]["elegida"] == d["generar"]["pasos"][0]["elegida"] and R["generar"]["quedan_p"] == d["generar"]["pasos"][0]["quedan"]
    # tras elegir, en cada vuelta solo entra 1 palabra nueva; la caché guarda claves y valores de todas.
    cache = GenerationCache(cfg)
    with torch.no_grad():
        model(t, cache=cache)
    assert cache.length == len(ids) and cache.layers[0].keys.shape == (1, cfg.num_heads, len(ids), cfg.d_model // cfg.num_heads)

    # 9 · perplejidad
    ev = d["evaluar"]
    final = ev["results"][-1]
    assert math.isclose(math.exp(final["loss"]), final["perplexity"], rel_tol=1e-3)
    R["evaluar"] = {"predicciones": ev["windows"] * cfg.context_length}
    return R


def compute() -> dict:
    d = compute_global()
    return {"global": d, "juguete": juguetes(), "real": reales(d)}


if __name__ == "__main__":
    import json
    out = compute()
    print(json.dumps({"juguete": out["juguete"], "real": out["real"]}, ensure_ascii=False, indent=1, default=str))

"""La fábrica GLOBAL: un mismo texto recorre todo el proyecto, de las letras a la evaluación.

    texto → tokenizador (fase 1) → datos → modelo entrenado (fase 2) → pérdida → un paso de AdamW
          → generar con caché y filtros (fase 4) → evaluar (fase 4)

Todo con el modelo REAL de runs/tiny (paso 702: 3,4 M parámetros, 128 números, 4 cabezas,
4 bloques) y comprobado contra el código con `assert`. `compute()` lo usa
scripts/visual_global.py para la página docs/visual/global.html.

Uso:  uv run python scripts/fabrica_global.py
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from llm.generate import load_trained_model
from llm.model.attention import causal_mask
from llm.model.generation import choose_next_token, filter_logits, generate
from llm.model.layers import softmax
from llm.model.transformer import GenerationCache, count_parameters
from llm.tokenizer.bpe import adjacent_pairs, merge_pair_in_word, pretokenize, split_into_bytes
from llm.tokenizer.gpt2_format import piece_to_visible_text
from llm.training.data import get_batch, load_tokens, split_into_stories
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm, cosine_learning_rate

ROOT = Path(__file__).parent.parent
RUN_DIR = ROOT / "runs" / "tiny"
CORPUS = ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt"
TEXT = ("Once upon a time, a girl named Zuzanna found a shiny key under the old oak tree. "
        "She ran home to show her mom, but the key was gone. Zuzanna was very sad.")
TRACED_WORDS = (" Zuzanna", " shiny", " girl")
GENERATION = {"temperatura": 0.8, "top_k": 40, "top_p": 0.9, "semilla": 7, "tokens": 30}
FOLLOWED_WEIGHT_TOKEN = " girl"  # el peso que seguimos en el paso de AdamW: su fila del Embedding


def r(value, digits: int = 4):
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if isinstance(value, list):
        return [r(item, digits) for item in value]
    return round(float(value), digits)


def visible(piece: bytes) -> str:
    return piece_to_visible_text(piece).replace("Ġ", "␣")


def trace_merges(tokenizer, word: str) -> list[dict]:
    """Lo mismo que Tokenizer.apply_merges, apuntando cada fusión."""
    pieces = split_into_bytes(word)
    steps = [{"piezas": [visible(p) for p in pieces], "fusion": None, "rango": None}]
    while len(pieces) > 1:
        known = [pair for pair in adjacent_pairs(pieces) if pair in tokenizer.merge_rank]
        if not known:
            break
        pair = min(known, key=tokenizer.merge_rank.__getitem__)
        pieces = merge_pair_in_word(pieces, pair)
        steps.append({"piezas": [visible(p) for p in pieces], "fusion": [visible(p) for p in pair],
                      "rango": tokenizer.merge_rank[pair], "candidatas": len(known)})
    assert list(pieces) == list(tokenizer.apply_merges(split_into_bytes(word)))
    return steps


def attention_weights(block, hidden: torch.Tensor) -> torch.Tensor:
    """Los porcentajes de atención de un bloque, (cabezas, posiciones, posiciones), comprobados."""
    attention = block.attention
    normalized = block.attention_norm(hidden)
    split = lambda tensor: rearrange(tensor, "b s (h d) -> b h s d", h=attention.num_heads)
    queries, keys = split(attention.q_proj(normalized)), split(attention.k_proj(normalized))
    values = split(attention.v_proj(normalized))
    positions = torch.arange(hidden.shape[1])
    queries, keys = attention.rope(queries, positions), attention.rope(keys, positions)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(queries.shape[-1])
    weights = softmax(scores.masked_fill(~causal_mask(hidden.shape[1]), float("-inf")), dim=-1)
    rebuilt = attention.output_proj(rearrange(weights @ values, "b h s d -> b s (h d)"))
    assert torch.allclose(rebuilt, attention(normalized), atol=1e-5)
    return weights[0]


def compute() -> dict:
    model, tokenizer, step = load_trained_model(RUN_DIR, None)
    run = json.loads((RUN_DIR / "run.json").read_text(encoding="utf-8"))
    show = lambda token_id: tokenizer.vocab[int(token_id)].decode("utf-8", errors="replace")
    config = model.config
    data = {"texto": TEXT, "paso": step, "config": run["model"], "ajustes": run["settings"]}

    # ── 1. Tokenizador ───────────────────────────────────────────────────────────────
    corpus = CORPUS.read_text(encoding="utf-8")
    stories = split_into_stories(corpus)
    pretokens = pretokenize(TEXT)
    ids = tokenizer.encode(TEXT)
    data["tokenizador"] = {
        "corpus_bytes": CORPUS.stat().st_size, "cuentos": len(stories), "vocab": len(tokenizer.vocab),
        "fusiones": len(tokenizer.merges), "especiales": tokenizer.special_tokens,
        "primeras_fusiones": [[visible(a), visible(b), visible(a + b)] for a, b in tokenizer.merges[:12]],
        "ultimas_fusiones": [[visible(a), visible(b), visible(a + b)] for a, b in tokenizer.merges[-5:]],
        "pretokens": pretokens, "bytes_texto": len(TEXT.encode("utf-8")),
        "trazas": {word: trace_merges(tokenizer, word) for word in TRACED_WORDS},
    }
    tokens = [show(i) for i in ids]
    data["ids"], data["tokens"] = ids, tokens
    assert tokenizer.decode(ids) == TEXT

    # ── 2. Datos ─────────────────────────────────────────────────────────────────────
    train, validation = load_tokens(Path(run["data"]) / "train.npy"), load_tokens(Path(run["data"]) / "val.npy")
    generator = torch.Generator().manual_seed(0)
    inputs, targets = get_batch(train, 2, 16, generator)
    data["datos"] = {
        "train": len(train), "val": len(validation), "bytes_por_token": round(CORPUS.stat().st_size / (len(train) + len(validation)), 2),
        "lote": [{"entrada": [show(i) for i in inputs[b]], "objetivo": [show(i) for i in targets[b]]} for b in range(2)],
    }

    # ── 3. El modelo por dentro ─────────────────────────────────────────────────────
    parts = {"Embedding": config.vocab_size * config.d_model, "Atención (W_Q, W_K, W_V, W_O)": 4 * config.d_model ** 2 * config.num_layers,
             "SwiGLU (W₁, W₂, W₃)": 3 * config.d_model * config.d_ff * config.num_layers,
             "RMSNorm": (2 * config.num_layers + 1) * config.d_model, "Capa de salida": config.vocab_size * config.d_model}
    assert sum(parts.values()) == count_parameters(model)
    token_tensor = torch.tensor([ids])
    with torch.no_grad():
        hidden = model.token_embeddings(token_tensor)
        stream = [hidden[0]]
        attention_maps, corrections = [], []
        for block in model.layers:
            attention_maps.append(attention_weights(block, hidden))
            after_attention = hidden + block.attention(block.attention_norm(hidden))
            out = after_attention + block.feed_forward(block.feed_forward_norm(after_attention))
            assert torch.allclose(out, block(hidden), atol=1e-5)
            corrections.append({"atencion": r((after_attention - hidden)[0].norm(dim=-1), 2), "swiglu": r((out - after_attention)[0].norm(dim=-1), 2)})
            hidden = out
            stream.append(hidden[0])
        logits = model.output_layer(model.final_norm(hidden))[0]
        assert torch.allclose(logits, model(token_tensor)[0], atol=1e-4)
        probabilities = softmax(logits, dim=-1)

        # «Lente»: qué predeciría el modelo si cortáramos tras cada bloque.
        def lens(position: int) -> list:
            rows = []
            for depth, vector in enumerate(stream):
                p = softmax(model.output_layer(model.final_norm(vector[position])), dim=-1)
                top = p.topk(3)
                rows.append({"tras": "Embedding" if depth == 0 else f"bloque {depth}", "top": [[show(i), r(v)] for v, i in zip(top.values, top.indices)]})
            return rows

    positions = []
    for position in range(len(ids)):
        top = probabilities[position].topk(5)
        entry = {"token": tokens[position], "top": [[show(i), r(v)] for v, i in zip(top.values, top.indices)]}
        if position + 1 < len(ids):
            p_real = probabilities[position, ids[position + 1]].item()
            entry.update({"siguiente": tokens[position + 1], "p": r(p_real, 5), "perdida": r(-math.log(p_real), 3),
                          "puesto": int((probabilities[position] > p_real).sum()) + 1})
        positions.append(entry)
    losses = [p["perdida"] for p in positions[:-1]]
    she = tokens.index(" She")
    named = tokens.index(" named")
    second_z = [i for i, t in enumerate(tokens) if t == " Z"][1]
    # Seguimos una predicción que sale bien: tras « girl», ¿« named»?
    girl = tokens.index(" girl")
    with torch.no_grad():
        x = stream[0][girl]
        rms = torch.sqrt(x.pow(2).mean() + model.layers[0].attention_norm.eps)
        final_vector = model.final_norm(stream[-1][girl])
        named_id = ids[girl + 1]
        logsumexp = torch.logsumexp(logits[girl], dim=0)
        assert math.isclose(math.exp(logits[girl, named_id] - logsumexp), probabilities[girl, named_id].item(), rel_tol=1e-4)
    follow = {"posicion": girl, "x": r(x[:4]), "rms": r(rms), "n": r(model.layers[0].attention_norm(x)[:4]), "norma_x": r(x.norm(), 2),
              "mira": [[tokens[int(np.argmax(attention_maps[b][h][girl]))] for h in range(config.num_heads)] for b in range(config.num_layers)],
              "mira_pct": [[r(attention_maps[b][h][girl].max(), 3) for h in range(config.num_heads)] for b in range(config.num_layers)],
              "z": r(final_vector[:4]), "logit": r(logits[girl, named_id]), "logit_max": r(logits[girl].max()), "logsumexp": r(logsumexp),
              "p": r(probabilities[girl, named_id], 5), "perdida": r(-math.log(probabilities[girl, named_id].item()), 4)}
    data["modelo"] = {
        "seguir": follow,
        "parametros": parts, "total": count_parameters(model),
        "embedding_primeros": [r(stream[0][i][:8], 3) for i in range(len(ids))],
        "normas": [r(vector.norm(dim=-1), 2) for vector in stream],
        "correcciones": corrections,
        "atencion": [r(layer, 3) for layer in attention_maps],  # [bloque][cabeza][posición][posición]
        "posiciones": positions, "perdida_media": r(sum(losses) / len(losses)), "perplejidad": r(math.exp(sum(losses) / len(losses)), 2),
        "she": she, "named": named, "segunda_z": second_z, "lente_named": lens(named), "lente_z": lens(second_z),
        "final_primeros": r(logits[named][:6], 3),
    }

    # ── 4. Un paso de entrenamiento con el texto (desde el estado guardado del paso 702) ─────
    checkpoint = torch.load(sorted(RUN_DIR.glob("step_*.pt"))[-1], weights_only=True)
    trainable, _, _ = load_trained_model(RUN_DIR, None)
    optimizer = AdamW(trainable.parameters(), betas=tuple(run["settings"]["betas"]), weight_decay=run["settings"]["weight_decay"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    s = run["settings"]
    optimizer.learning_rate = cosine_learning_rate(step, s["max_learning_rate"], s["min_learning_rate"], s["warmup_steps"], s["total_steps"])
    inputs, targets = token_tensor[:, :-1], token_tensor[:, 1:]
    optimizer.zero_grad()
    loss = cross_entropy(trainable(inputs), targets)
    loss.backward()
    row = tokenizer.id_by_piece[FOLLOWED_WEIGHT_TOKEN.encode()]
    weight = trainable.token_embeddings.weight
    raw_gradient = weight.grad[row, 0].item()
    norm = clip_gradient_norm(trainable.parameters(), s["grad_clip"])
    scale = min(1.0, s["grad_clip"] / (norm + 1e-6))
    index = 0  # el Embedding es el primer parámetro
    assert optimizer.parameters[index] is weight
    before = {"w": weight[row, 0].item(), "g": weight.grad[row, 0].item(),
              "m": optimizer.first_moment[index][row, 0].item(), "v": optimizer.second_moment[index][row, 0].item()}
    count_before = optimizer.step_count
    optimizer.step()
    after = {"w": weight[row, 0].item(), "m": optimizer.first_moment[index][row, 0].item(), "v": optimizer.second_moment[index][row, 0].item()}
    beta1, beta2 = optimizer.betas
    t = count_before + 1
    lr, wd = optimizer.learning_rate, optimizer.weight_decay
    m_new = beta1 * before["m"] + (1 - beta1) * before["g"]
    v_new = beta2 * before["v"] + (1 - beta2) * before["g"] ** 2
    w_new = before["w"] * (1 - lr * wd) - (lr / (1 - beta1 ** t)) * m_new / (math.sqrt(v_new) / math.sqrt(1 - beta2 ** t) + optimizer.eps)
    assert math.isclose(m_new, after["m"], rel_tol=1e-4, abs_tol=1e-9) and math.isclose(w_new, after["w"], rel_tol=1e-4, abs_tol=1e-8)
    with torch.no_grad():
        loss_after = cross_entropy(trainable(inputs), targets).item()
    metrics = [json.loads(line) for line in (RUN_DIR / "metrics.jsonl").read_text().splitlines()]
    data["entrenamiento"] = {
        "curva": [[m["step"], m["loss"], m["lr"]] for m in metrics if "loss" in m],
        "validacion": [[m["step"], round(m["val_loss"], 4)] for m in metrics if "val_loss" in m],
        "paso": {"lr": lr, "t": t, "perdida_antes": r(loss.item()), "perdida_despues": r(loss_after), "norma": r(norm), "escala": r(scale),
                 "token": FOLLOWED_WEIGHT_TOKEN, "fila": row, "g_bruto": raw_gradient, "antes": before, "despues": after,
                 "beta1": beta1, "beta2": beta2, "wd": wd, "eps": optimizer.eps},
    }

    # ── 5. Generar (con caché, temperatura y filtros) ───────────────────────────────
    g = GENERATION
    generator = torch.Generator().manual_seed(g["semilla"])
    cache = GenerationCache(config)
    steps = []
    with torch.no_grad():
        logits_now = model(token_tensor, cache=cache)[0, -1]
        chosen_ids = []
        for _ in range(g["tokens"]):
            scaled = logits_now / g["temperatura"]
            kept = filter_logits(scaled, g["top_k"], g["top_p"])
            p = softmax(kept, dim=-1)
            top = p.topk(5)
            token = choose_next_token(logits_now, g["temperatura"], generator, g["top_k"], g["top_p"])
            steps.append({"cache": cache.length, "quedan": int(torch.isfinite(kept).sum()), "elegida": show(token),
                          "top": [[show(i), r(v, 3)] for v, i in zip(top.values, top.indices) if v > 0]})
            chosen_ids.append(token)
            logits_now = model(torch.tensor([[token]]), cache=cache)[0, -1]
    started = time.perf_counter()
    with_cache = generate(model, ids, g["tokens"], g["temperatura"], None, torch.Generator().manual_seed(g["semilla"]), g["top_k"], g["top_p"], use_cache=True)
    seconds_cache = time.perf_counter() - started
    started = time.perf_counter()
    without_cache = generate(model, ids, g["tokens"], g["temperatura"], None, torch.Generator().manual_seed(g["semilla"]), g["top_k"], g["top_p"], use_cache=False)
    seconds_plain = time.perf_counter() - started
    assert with_cache == without_cache == chosen_ids
    data["generar"] = {**g, "pasos": steps, "texto": tokenizer.decode(chosen_ids), "segundos_cache": round(seconds_cache, 3),
                       "segundos_sin": round(seconds_plain, 3), "identico": with_cache == without_cache}

    # ── 6. Evaluar ───────────────────────────────────────────────────────────────────
    data["evaluar"] = json.loads((RUN_DIR / "evaluation.json").read_text(encoding="utf-8"))
    return data


def print_factory(d: dict) -> None:
    tk, m, e, gen = d["tokenizador"], d["modelo"], d["entrenamiento"], d["generar"]
    print(f"TEXTO: {d['texto']}\n")
    print(f"━━ 1. Tokenizador · corpus {tk['corpus_bytes']:,} bytes, {tk['cuentos']:,} cuentos → {tk['fusiones']:,} fusiones, vocabulario {tk['vocab']:,}")
    print("   primeras fusiones aprendidas:", " · ".join(f"{a}+{b}→{c}" for a, b, c in tk["primeras_fusiones"]))
    print(f"   pretokens ({len(tk['pretokens'])}): {tk['pretokens']}")
    for word, steps in tk["trazas"].items():
        print(f"   {word!r}:", " → ".join("".join(f"[{p}]" for p in s["piezas"]) + (f" (rango {s['rango']})" if s["rango"] is not None else "") for s in steps))
    print(f"   {tk['bytes_texto']} bytes → {len(d['ids'])} tokens: {d['ids']}")
    print(f"\n━━ 2. Datos · train {d['datos']['train']:,} tokens · val {d['datos']['val']:,} · {d['datos']['bytes_por_token']} bytes por token")
    for b in d["datos"]["lote"]:
        print(f"   entrada  {''.join(b['entrada'])!r}\n   objetivo {''.join(b['objetivo'])!r}")
    print(f"\n━━ 3. Modelo del paso {d['paso']} · {m['total']:,} parámetros: " + " · ".join(f"{k} {v:,}" for k, v in m["parametros"].items()))
    print("   tamaño del vector de cada palabra tras Embedding y cada bloque (primeras 6):", [row[:6] for row in m["normas"]])
    for layer in range(len(m["atencion"])):
        heads = m["atencion"][layer]
        print(f"   bloque {layer + 1}, «She» mira sobre todo a: " + " · ".join(
            f"cabeza {h}: {d['tokens'][int(np.argmax(heads[h][m['she']]))]!r} {max(heads[h][m['she']]):.0%}" for h in range(len(heads))))
    print("   lente tras « named»:", " | ".join(f"{row['tras']}: {row['top'][0][0]!r} {row['top'][0][1]:.0%}" for row in m["lente_named"]))
    print("   lente tras el 2.º « Z»:", " | ".join(f"{row['tras']}: {row['top'][0][0]!r} {row['top'][0][1]:.0%}" for row in m["lente_z"]))
    for p in m["posiciones"][:-1]:
        print(f"   tras {p['token']!r:>10} → real {p['siguiente']!r:>10} p={p['p']:.4f} pérdida={p['perdida']:.3f} puesto {p['puesto']:>5} · favoritas: "
              + ", ".join(f"{w!r} {v:.0%}" for w, v in p["top"][:3]))
    print(f"   pérdida media {m['perdida_media']} → perplejidad del texto {m['perplejidad']}")
    p = e["paso"]
    print(f"\n━━ 4. Un paso de AdamW con este texto · lr {p['lr']:.6f} · pérdida {p['perdida_antes']} → {p['perdida_despues']} · norma {p['norma']} (escala {p['escala']})")
    print(f"   peso Embedding[{p['token']!r}][0]: w {p['antes']['w']:.6f} · g {p['antes']['g']:.6f} · m {p['antes']['m']:.3e}→{p['despues']['m']:.3e} · v {p['antes']['v']:.3e}→{p['despues']['v']:.3e} · w nuevo {p['despues']['w']:.6f}")
    print(f"\n━━ 5. Generar (T {gen['temperatura']}, top-k {gen['top_k']}, top-p {gen['top_p']}, semilla {gen['semilla']}): {gen['texto']!r}")
    for s in gen["pasos"][:8]:
        print(f"   caché {s['cache']:>3} · quedan {s['quedan']:>3} · elige {s['elegida']!r:>10} · " + ", ".join(f"{w!r} {v:.0%}" for w, v in s["top"][:3]))
    print(f"   con caché {gen['segundos_cache']} s · sin caché {gen['segundos_sin']} s · ¿idéntico? {gen['identico']}")
    print("\n━━ 6. Evaluar:", " · ".join(f"paso {row['step']}: ppl {row['perplexity']}, top-1 {row['top1']:.0%}" for row in d["evaluar"]["results"]))


if __name__ == "__main__":
    print_factory(compute())

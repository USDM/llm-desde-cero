"""Las figuras del libro (SVG), dibujadas con matplotlib a partir de scripts/libro/datos.json."""

import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AZUL, NARANJA, AQUA, AMARILLO, MORADO, GRIS = "#257de0", "#f47230", "#00a888", "#f2a600", "#8a63d2", "#9a9a94"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e6e6e2", "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "svg.fonttype": "none"})


def svg(fig) -> str:
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    text = buffer.getvalue()
    return text[text.index("<svg"):]


def vis(token: str) -> str:
    return token.replace(" ", "␣").replace("\n", "⏎")


def curva_entrenamiento(metrics):
    train = [(m["step"], m["loss"]) for m in metrics if "loss" in m]
    val = [(m["step"], m["val_loss"]) for m in metrics if "val_loss" in m]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.plot(*zip(*train), color=AZUL, lw=1.4, label="entrenamiento (cada lote)")
    ax.plot(*zip(*val), color=NARANJA, lw=2, marker="o", ms=4, ls="--", label="validación (cuentos no vistos)")
    ax.axhline(math.log(10000), color=GRIS, lw=1, ls=":")
    ax.text(700, math.log(10000) + 0.15, "ln 10.000 = 9,21 (adivinar al azar)", ha="right", color="#666", fontsize=8)
    ax.set_xlabel("paso de entrenamiento"); ax.set_ylabel("pérdida"); ax.set_ylim(0, 10); ax.legend(frameon=False)
    return svg(fig)


def curva_lr(metrics):
    lr = [(m["step"], m["lr"] * 1000) for m in metrics if "lr" in m]
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    ax.plot(*zip(*lr), color=AQUA, lw=2)
    ax.axvline(100, color=GRIS, ls=":", lw=1); ax.text(108, 0.12, "fin del calentamiento", fontsize=8, color="#666")
    ax.set_xlabel("paso"); ax.set_ylabel("learning rate × 1000")
    return svg(fig)


def evaluacion(results):
    steps = [r["step"] for r in results]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    a1.plot(steps[1:], [r["perplexity"] for r in results[1:]], color=AZUL, marker="o", lw=2)
    for r in results[1:]:
        a1.annotate(f"{r['perplexity']:.1f}".replace(".", ","), (r["step"], r["perplexity"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    a1.set_title("perplejidad (más baja = mejor)", fontsize=9); a1.set_xlabel("paso"); a1.set_ylim(0, 60)
    a2.plot(steps, [r["top1"] * 100 for r in results], color=AZUL, marker="o", lw=2, label="top-1")
    a2.plot(steps, [r["top5"] * 100 for r in results], color=NARANJA, marker="s", lw=2, ls="--", label="top-5")
    a2.set_title("examen: % de aciertos", fontsize=9); a2.set_xlabel("paso"); a2.set_ylim(0, 55); a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return svg(fig)


def mapa_atencion(matrix, tokens, title, highlight=()):
    m = np.array(matrix, dtype=float)
    mask = np.triu(np.ones_like(m, dtype=bool), 1)
    shown = np.ma.array(np.sqrt(m), mask=mask)
    n = len(tokens)
    fig, ax = plt.subplots(figsize=(5.3, 5.3))
    cmap = matplotlib.colormaps["Blues"].copy(); cmap.set_bad("#ecece8")
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    labels = [vis(t) for t in tokens]
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=6, family="DejaVu Sans Mono")
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=6, family="DejaVu Sans Mono")
    for i in highlight:
        ax.get_yticklabels()[i].set_color(NARANJA); ax.get_yticklabels()[i].set_fontweight("bold")
    ax.grid(False); ax.set_title(title, fontsize=9)
    ax.set_xlabel("palabra a la que mira"); ax.set_ylabel("palabra que mira")
    return svg(fig)


def perdidas_por_posicion(positions):
    rows = positions[:-1]
    losses = [p["perdida"] for p in rows]
    colors = [AQUA if l < 1 else (AMARILLO if l < 5 else NARANJA) for l in losses]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.bar(range(len(rows)), losses, color=colors)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([vis(p["siguiente"]) for p in rows], rotation=90, fontsize=6.5, family="DejaVu Sans Mono")
    ax.set_ylabel("pérdida = −ln p"); ax.set_title("La pérdida de cada palabra del texto (debajo: la palabra que había que adivinar)", fontsize=9)
    return svg(fig)


def barras_probabilidad(detalle, keys, labels, title):
    rows = detalle[:12]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    width = 0.8 / len(keys)
    for j, (key, label, color) in enumerate(zip(keys, labels, [AZUL, NARANJA, AQUA])):
        ax.bar(np.arange(len(rows)) + j * width, [r[key] * 100 for r in rows], width, color=color, label=label)
    ax.set_xticks(np.arange(len(rows)) + width * (len(keys) - 1) / 2)
    ax.set_xticklabels([vis(r["palabra"]) for r in rows], rotation=45, ha="right", family="DejaVu Sans Mono", fontsize=8)
    ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8); ax.set_title(title, fontsize=9)
    return svg(fig)


def temperaturas(deslizador):
    words = [vis(w) for w, _, _ in deslizador[:8]]
    scores = np.array([s for _, s, _ in deslizador[:8]])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for j, (t, color) in enumerate([(0.5, AZUL), (1.0, NARANJA), (1.5, AQUA)]):
        p = np.exp(scores / t - (scores / t).max()); p /= p.sum()
        ax.bar(np.arange(len(words)) + j * 0.27, p * 100, 0.27, color=color, label=f"temperatura {str(t).replace('.', ',')}")
    ax.set_xticks(np.arange(len(words)) + 0.27); ax.set_xticklabels(words, family="DejaVu Sans Mono")
    ax.set_ylabel("% (entre estas 8)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Tras «Once upon a time»: la misma puntuación, repartida con tres temperaturas", fontsize=9)
    return svg(fig)


def nucleo(vueltas):
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.bar(range(1, len(vueltas) + 1), [v["nucleo"] for v in vueltas], color=AZUL)
    ax.set_yscale("log"); ax.set_xlabel("vuelta (palabra escrita)"); ax.set_ylabel("palabras que quedan")
    ax.set_title("top-p 0,9: cuántas palabras quedan en cada vuelta (escala logarítmica)", fontsize=9)
    return svg(fig)


def crecimiento_vector(normas, posicion, palabra):
    values = [row[posicion] for row in normas]
    fig, ax = plt.subplots(figsize=(5.6, 2.0))
    labels = ["Embedding"] + [f"bloque {i}" for i in range(1, len(values))]
    ax.barh(labels[::-1], values[::-1], color=AZUL)
    for i, v in enumerate(values[::-1]):
        ax.text(v + 0.4, i, f"{v:.1f}".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel(f"tamaño del vector de «{palabra}» (‖x‖)")
    return svg(fig)


def escala(sizes):
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    names = [s["nombre"] for s in sizes]
    D_MODEL = {"XS": 64, "S": 128, "M": 256, "L": 384}
    emb = np.array([2 * 10000 * D_MODEL[s["nombre"]] for s in sizes]) / 1e6
    total = np.array([s["parametros"] for s in sizes]) / 1e6
    ax.barh(names, total - emb, color=AZUL, label="bloques (atención + SwiGLU)")
    ax.barh(names, emb, left=total - emb, color="#c9c9c4", label="tablas de palabras")
    for i, s in enumerate(sizes):
        ax.text(total[i] + 0.2, i, f"{total[i]:.1f} M".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel("millones de parámetros"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    return svg(fig)


def bf16_vs_fp32(gpu):
    p = gpu["perdidas"]
    fig, ax = plt.subplots(figsize=(6.2, 2.2))
    ax.plot(range(1, 11), p["fp32"], color=AZUL, marker="o", lw=2, label="fp32 (= antes de la fase 3, cifra a cifra)")
    ax.plot(range(1, 11), p["bf16"], color=AQUA, marker="s", lw=1.6, ls="--", label="bf16")
    ax.set_xlabel("paso"); ax.set_ylabel("pérdida"); ax.legend(frameon=False, fontsize=8)
    return svg(fig)


def todas(d) -> dict:
    g = d["global"]
    tokens = g["tokens"]
    return {
        "curva": curva_entrenamiento(d["metrics"]),
        "lr": curva_lr(d["metrics"]),
        "evaluacion": evaluacion(d["evaluar"]["tabla"]["results"]),
        "atencion_b1": mapa_atencion(g["modelo"]["atencion"][0][0], tokens, "Bloque 1, cabeza 0: la atención está repartida", [g["modelo"]["she"]]),
        "atencion_b4": mapa_atencion(g["modelo"]["atencion"][3][1], tokens, "Bloque 4, cabeza 1: «She» se mira a sí misma; muchas miran a un «.»", [g["modelo"]["she"]]),
        "perdidas": perdidas_por_posicion(g["modelo"]["posiciones"]),
        "filtros": barras_probabilidad(d["filtros"]["detalle"], ["antes", "top_k", "top_p"], ["sin filtro", "top-k 5", "top-p 0,9"],
                                       "Tras «Once upon a time, there was a little»: los porcentajes con y sin filtros"),
        "temperaturas": temperaturas(d["generar"]["deslizador"]),
        "nucleo": nucleo(d["filtros"]["vueltas"]),
        "crecimiento": crecimiento_vector(g["modelo"]["normas"], g["modelo"]["seguir"]["posicion"], "girl"),
        "escala": escala(d["herramientas"]["escala"]),
        "bf16": bf16_vs_fp32(d["gpu"]),
    }

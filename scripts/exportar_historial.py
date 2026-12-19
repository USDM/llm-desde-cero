"""Exporta la historia de los PR (descripción y comentarios) a docs/historial/, para el repositorio público.

El trabajo se hace en un repositorio privado (USDM/llm-desde-cero-privado); el público lleva el mismo historial
de commits pero no sus páginas de PR. Este script guarda cada PR como un Markdown legible, con los enlaces
entre PR convertidos en enlaces entre archivos, y se niega a escribir si encuentra datos privados.

Uso:  uv run python scripts/exportar_historial.py            (necesita `gh` con acceso al repo privado)
"""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = "USDM/llm-desde-cero-privado"
SALIDA = Path(__file__).parent.parent / "docs" / "historial"
# Genérico a propósito (no nombra ningún dato concreto): correos que no sean noreply, máquinas de Tailscale,
# rutas de una máquina y claves con forma de token.
PRIVADO = re.compile(r"[\w.+-]+@(?!users\.noreply\.github\.com|anthropic\.com|github\.com)[\w-]+\.[\w.-]+|\.ts\.net\b|/home/[a-z]|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}")


def gh(*args) -> str:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=True).stdout


def api(ruta: str) -> list:
    salida = gh("api", ruta, "--paginate")
    return [x for trozo in re.split(r"(?<=\])\s*(?=\[)", salida.strip()) if trozo for x in json.loads(trozo)]


def enlaces(texto: str) -> str:
    """Enlaces a los PR del repositorio privado → al archivo exportado de ese PR."""
    texto = re.sub(r"https://github\.com/USDM/llm-desde-cero(?:-privado)?/pull/(\d+)", lambda m: f"pr-{int(m.group(1)):02d}.md", texto)
    return re.sub(r"https://github\.com/USDM/llm-desde-cero(?:-privado)?/(?:blob|tree)/[^/\s)]+/", "../../", texto)


def main() -> None:
    prs = json.loads(gh("pr", "list", "-R", REPO, "--state", "all", "--limit", "500",
                        "--json", "number,title,state,createdAt,mergedAt,headRefName,body"))
    prs.sort(key=lambda p: p["number"])
    SALIDA.mkdir(parents=True, exist_ok=True)
    filas = []
    for pr in prs:
        n = pr["number"]
        comentarios = api(f"repos/{REPO}/issues/{n}/comments?per_page=100")
        revisiones = [r for r in api(f"repos/{REPO}/pulls/{n}/reviews?per_page=100") if r.get("body")]
        estado = f"integrado el {pr['mergedAt'][:10]}" if pr["state"] == "MERGED" else {"OPEN": "abierto", "CLOSED": "cerrado sin integrar"}[pr["state"]]
        partes = [f"# PR #{n} · {pr['title']}", "",
                  f"- Rama: `{pr['headRefName']}`", f"- Abierto el {pr['createdAt'][:10]} · {estado}", "", "## Descripción", "",
                  pr["body"] or "_(sin descripción)_"]
        for c in sorted(comentarios + revisiones, key=lambda c: c.get("created_at") or c.get("submitted_at") or ""):
            fecha = (c.get("created_at") or c.get("submitted_at") or "")[:10]
            partes += ["", f"## Comentario de {c['user']['login']} · {fecha}", "", c["body"]]
        texto = enlaces("\n".join(partes)) + "\n"
        if encontrado := PRIVADO.search(texto):
            sys.exit(f"PR #{n}: contiene un dato privado («{encontrado.group(0)}»); no se exporta nada")
        (SALIDA / f"pr-{n:02d}.md").write_text(texto, encoding="utf-8")
        filas.append(f"| [#{n}](pr-{n:02d}.md) | {pr['title'].replace('|', '·')} | {estado} |")
    indice = ["# Cómo se construyó, PR a PR", "",
              "El proyecto se construyó en pull requests pequeños, cada uno con su descripción: qué se hizo, por qué y cómo "
              "se comprobó. Aquí están todos, en orden, tal como se escribieron (los enlaces entre PR llevan a estos archivos).",
              "", "| PR | Título | Estado |", "|---|---|---|", *filas, ""]
    (SALIDA / "README.md").write_text("\n".join(indice), encoding="utf-8")
    print(f"Exportados {len(prs)} PR a {SALIDA}")


if __name__ == "__main__":
    main()

"""20 · KVCache.append: reservar sitio una vez y escribir cada palabra en su fila."""

import torch
from motor import Traza, matriz, num, piezas

from llm.model.attention import KVCache

CAP = 6
PALABRAS = ["Once", "␣upon", "␣a", "␣time", ","]
TANDAS = [3, 1, 1]  # el comienzo de una vez; luego palabra a palabra


def construir() -> Traza:
    torch.manual_seed(1)
    K = torch.randn(1, 1, len(PALABRAS), 2).round(decimals=2)
    V = torch.randn(1, 1, len(PALABRAS), 2).round(decimals=2)
    t = Traza(slug="cache", archivo="src/llm/model/attention.py", funcion="KVCache.append",
              ceja="Generar · paso a paso", titulo="Cómo la caché guarda las claves y los valores",
              intro_titulo="Pulsa «Siguiente» para guardar en la caché el comienzo y dos palabras más",
              intro_texto=f"Al generar, cada palabra nueva necesita las claves (K) y los valores (V) de todas las anteriores. La caché los guarda para no recalcularlos. Aquí, una caché con sitio para {CAP} posiciones y vectores de 2 números.",
              efecto_titulo="Las palabras que van llegando", leyenda=(("par", "lo que se escribe ahora"), ("fus", "ya guardado")),
              paneles=(("Las claves guardadas (K)", f"El espacio reservado: {CAP} filas."), ("Los valores guardados (V)", "Igual, para los valores.")),
              modo_bloque="Paso", modo_seccion="Llegada", secciones=("El comienzo (3 palabras)", "Palabra 4", "Palabra 5"),
              descripcion="Vas a ver por qué generar con caché hace 62 veces menos cuentas y da el mismo texto.")
    cache = KVCache(CAP)
    ocup = 0
    reservado = False
    def tabla(M, nuevas_filas):
        filas = [[num(M[0, 0, r, c].item(), 2) for c in range(2)] if r < ocup or r in nuevas_filas else ["vacía", "vacía"] for r in range(CAP)] if reservado else [["—", "—"]]
        return matriz(filas, etiquetas_filas=[f"pos {r}" for r in range(CAP)] if reservado else ["—"], marcas={(r, c) for r in nuevas_filas for c in range(2)}, nuevas={(r, c) for r in range(ocup) for c in range(2)}, apagadas={(r, c) for r in range(CAP) for c in range(2) if r >= ocup and r not in nuevas_filas} if reservado else set())
    ef = lambda hasta, nuevas: piezas(PALABRAS[:hasta], ["par" if i in nuevas else "fus" for i in range(hasta)], peq=False)
    vs = lambda **x: [("Sitio", "capacity", str(CAP)), ("Guardadas", "self._length", str(ocup)), ("Llegan", "new_positions", x.get("n", "")), ("Hasta", "end", x.get("e", ""))]
    for s, n in enumerate(TANDAS):
        k_new, v_new = K[:, :, ocup:ocup + n], V[:, :, ocup:ocup + n]
        nuevas = list(range(ocup, ocup + n))
        t.paso("batch, heads, new_positions, head_dim = new_keys.shape", f"Llegan {n} palabra{'s' if n > 1 else ''}", f"Mira cuántas posiciones nuevas trae: {n}" + (" (el comienzo entero, de una vez)." if n > 1 else " (solo la palabra recién elegida)."),
               seccion=s, efecto=ef(ocup + n, nuevas), vars=vs(n=str(n)), paneles=(tabla(K, []), tabla(V, [])))
        t.paso("if self._length + new_positions > self.capacity:", f"¿Caben? {ocup} + {n} ≤ {CAP}: sí", f"Si no cupieran daría un error; el generador deja de usar la caché antes de que pase.",
               seccion=s, efecto=ef(ocup + n, nuevas), vars=vs(n=str(n)), paneles=(tabla(K, []), tabla(V, [])))
        if not reservado:
            reservado = True
            t.paso("if self._reserved_keys is None:", f"Primera vez: reserva {CAP} filas de golpe", "Reserva el espacio para todo el contexto una sola vez. Copiar las tablas enteras en cada vuelta (como hacía la primera versión) se comía casi toda la ganancia.",
                   seccion=s, efecto=ef(ocup + n, nuevas), vars=vs(n=str(n)), paneles=(tabla(K, []), tabla(V, [])), cambia=(True, True))
        end = ocup + n
        t.paso("end = self._length + new_positions", f"Escribirá de la fila {ocup} a la {end - 1}", f"Las nuevas van justo detrás de las guardadas.", seccion=s, efecto=ef(end, nuevas), vars=vs(n=str(n), e=str(end)), paneles=(tabla(K, []), tabla(V, [])))
        t.paso("self._reserved_keys[:, :, self._length:end] = new_keys", "Escribe las claves en su sitio", "Sin mover lo que ya estaba: solo se rellenan las filas nuevas.",
               seccion=s, efecto=ef(end, nuevas), vars=vs(n=str(n), e=str(end)), paneles=(tabla(K, nuevas), tabla(V, [])), cambia=(True, False))
        t.paso("self._reserved_values[:, :, self._length:end] = new_values", "Y los valores", "Igual con los valores.",
               seccion=s, efecto=ef(end, nuevas), vars=vs(n=str(n), e=str(end)), paneles=(tabla(K, nuevas), tabla(V, nuevas)), cambia=(False, True))
        keys, values = cache.append(k_new, v_new)
        ocup = end
        t.paso("return self.keys, self.values", f"Devuelve las {ocup} guardadas", f"Devuelve una «vista» de las filas ocupadas (0 a {ocup - 1}), sin copiar nada. La atención de la palabra nueva comparará su consulta con estas {ocup} claves.",
               seccion=s, para="seccion", efecto=ef(ocup, []), vars=vs(n=str(n), e=str(end)), paneles=(tabla(K, []), tabla(V, [])), cambia=(True, True),
               resumen={"seccion": (f"Guardadas {ocup} palabras", f"Llegaron {n}, se escribieron en las filas {ocup - n} a {ocup - 1} y la caché devuelve las {ocup}. Solo se calculó lo de las nuevas.")})
        assert torch.equal(keys, K[:, :, :ocup]) and torch.equal(values, V[:, :, :ocup]), "no coincide con KVCache.append"
    return t

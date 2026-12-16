# Especificación — Tokenizador BPE desde cero

Modalidad: automático + ahorro · Rigor 1 (repo de aprendizaje) · Sin IA de producto.

## A.1 — Qué ve y hace quien lo usa

- **Entrenar:** un comando lee la validación de TinyStories y deja en una carpeta dos
  ficheros: el vocabulario (`vocab.json`) y la lista de fusiones (`merges.txt`). Mientras
  trabaja enseña cuántas fusiones lleva y al final cuánto tardó.
- **Codificar:** un comando recibe una frase y enseña los números y, debajo, cada trozo
  como texto, para ver dónde cortó.
- **Decodificar:** un comando recibe números y devuelve el texto.
- **Desde Python:** `train_bpe(...)` para entrenar y una clase `Tokenizer` con `encode`,
  `decode`, `save` y `from_dir`.
- **Descargar datos:** un script baja la validación de TinyStories (22,5 MB) a `data/`.

Reglas:
- Los números 0–255 son los 256 bytes; después van los tokens especiales y después una
  entrada por cada fusión, en el orden en que se aprendió.
- El tamaño del vocabulario cuenta todo (bytes + especiales + fusiones).
- Antes de BPE, el texto se corta en «palabras» con la expresión regular de GPT-2; las
  fusiones nunca cruzan esos cortes.
- `<|endoftext|>` marca el final de un documento: nunca se fusiona con nada y siempre es un
  único número.
- Si dos pares empatan en frecuencia, se fusiona el mayor por orden alfabético de bytes.
  Así el resultado es siempre el mismo.
- Cualquier texto vuelve idéntico tras codificar y decodificar.
- Si te inventas números que no forman texto válido, se decodifican como «�» en vez de fallar.

Errores: vocabulario demasiado pequeño, fichero que no existe o no es UTF-8, y número fuera
del vocabulario dan un mensaje claro.

## A.2 — Intención y dominio

Fiel a la necesidad v1: aprender BPE construyéndolo, con TinyStories pequeño y 10.000
tokens. Nada de lo de arriba amplía el alcance.

## A.3 — Factibilidad

- El repo solo tiene el esqueleto: no hay nada que romper.
- Hacen falta dos librerías: `regex` (la expresión de GPT-2 usa categorías Unicode que el
  `re` estándar no entiende) y `tiktoken`, solo para los tests, como referencia.
- El fichero de TinyStories está accesible (22.502.601 bytes, comprobado hoy).
- **Rendimiento:** la versión «de libro» recuenta todos los pares en cada una de las 10.000
  rondas; en Python serían horas. La versión **incremental** solo recalcula las palabras
  afectadas por la fusión y entra en minutos. Haremos las dos: la incremental para usarla y
  la de libro para entenderla y comprobar que dan lo mismo.

## A.4 — Diseño

- `src/llm/tokenizer/bpe.py` — cortar en palabras y entrenar.
- `src/llm/tokenizer/tokenizer.py` — codificar, decodificar, guardar y cargar.
- `src/llm/tokenizer/__main__.py` — los comandos `train`, `encode` y `decode`.
- `scripts/descargar_tinystories.sh` — la descarga.
- El entrenamiento trabaja sobre **palabras únicas con su frecuencia** (en TinyStories
  « the» aparece cientos de miles de veces, pero se cuenta una sola vez con su peso).
- Se guarda en el **formato de GPT-2**: legible a ojo (el espacio se ve como «Ġ», que se
  explica en el PR) y compatible con el vocabulario oficial de GPT-2, para poder
  compararnos con él. Nada de pickle: cargar un tokenizador no ejecuta código.

## A.5 — Límites

- Entrenar 10.000 tokens con la validación de TinyStories: **≤ 5 minutos** en esta máquina.
- Memoria: **≤ 4 GB** de pico.
- Todos los tests: **≤ 60 segundos**.

## A.6 — Cómo sabremos que está hecho

- **El ejemplo a mano:** con «low×5 lower×2 newest×6 widest×3» las primeras fusiones son
  `s+t`, `e+st`, `o+w`, `l+ow`.
- **Las dos versiones coinciden:** la incremental y la de libro dan las mismas fusiones.
- **Ida y vuelta:** frases con tildes, ñ, emojis, saltos de línea, espacios repetidos, vacía
  y con `<|endoftext|>` vuelven idénticas.
- **Igual que GPT-2:** cargando el vocabulario oficial de GPT-2, nuestros números coinciden
  con los de tiktoken.
- **Token especial:** `<|endoftext|>` es un único número y no se pega a lo de al lado.
- **Guardar y cargar** no cambia nada.
- **Errores** con mensaje claro.
- **Con TinyStories de verdad:** entrena dentro de los límites; « the», « Once» y « upon»
  son un token; una palabra rara sale en varios trozos. Esto se mira a mano y los tiempos
  quedan en el PR.

Hecho = todo eso en verde, PR con «Cómo funciona» revisado y mergeado por Uriel, y fichas
del sistema escritas.

Queda fuera: tokenizar los 2 GB en streaming y repartir el trabajo entre núcleos (fase 3).

## A.7 — Búsqueda de puntos débiles

- En el chat expliqué que primero se fusiona `e+s`; con la regla de empate es `s+t`. El PR
  lo aclara.
- Si hubiera dos tokens especiales y uno contuviera al otro, gana el más largo. Añadido.
- Los saltos de línea de Windows se tratan como texto normal; la prueba de ida y vuelta lo cubre.
- **Riesgos aceptados:** la comparación con GPT-2 necesita internet la primera vez (sin red
  se salta) y el fichero se lee entero en memoria, que con 2 GB no valdría (fase 3).

## A.8 — Firma

Firmado por Uriel el 2026-12-16 (intención, dominio e ingeniería). Congelada v1.

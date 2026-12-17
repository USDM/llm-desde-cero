"""La fábrica completa del tokenizador: de un fichero de cuentos a números y de vuelta.

Recorre, en el orden en que ocurren en la vida real, TODAS las funciones que crea el PR
de TK-tokenizador-bpe-3 (y las del PR anterior que reutiliza):

    A. Entrenar y guardar      (comando train)
    B. Qué quedó en el disco   (formato GPT-2)
    C. Cargar                  (from_dir)
    D. Codificar una frase     (encode)
    E. Decodificar             (decode)
    F. Lo mismo desde la terminal (comandos encode / decode y un error)

Uso (tarda ~20 s porque entrena de verdad con TinyStories):

    uv run python scripts/fabrica_tokenizer.py
    uv run python scripts/fabrica_tokenizer.py "tu propia frase"
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import adjacent_pairs, merge_pair_in_word, pretokenize, split_into_bytes, split_on_special_tokens
from llm.tokenizer.gpt2_format import BYTE_TO_CHARACTER, piece_to_visible_text, visible_text_to_piece

TRAINING_FILE = Path("data/TinyStoriesV2-GPT4-valid.txt")
VOCAB_SIZE = 10000
EXAMPLE_TEXT = "The cat sat. The cat ran.<|endoftext|>Lily smiled!"


def show(piece: bytes) -> str:
    return piece_to_visible_text(piece)


def show_word(word) -> str:
    return " ".join(show(piece) for piece in word)


def print_block(letter: str, title: str) -> None:
    print(f"\n{'═' * 78}\n {letter}. {title}\n{'═' * 78}")


def print_station(number: str, functions: str, enters: str, leaves: str) -> None:
    print(f"\n━━ Estación {number} · {functions}")
    print(f"   entra: {enters}")
    print(f"   sale:  {leaves}\n")


def run_command(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "llm.tokenizer", *arguments],
                          capture_output=True, text=True)


def run_factory(text: str, workdir: Path) -> None:
    if not TRAINING_FILE.exists():
        sys.exit(f"Falta {TRAINING_FILE}: ejecuta ./scripts/descargar_tinystories.sh")
    tokenizer_dir = workdir / "tinystories-10k"

    # ------------------------------------------------------------------ A
    print_block("A", "ENTRENAR Y GUARDAR (comando train)")
    print_station("A1", "main → run_train → train_bpe(on_progress=print_training_progress) → Tokenizer(...).save",
                  f"{TRAINING_FILE} (22 MB de cuentos)", f"carpeta {tokenizer_dir.name}/ con vocab.json y merges.txt")
    print(f"   $ python -m llm.tokenizer train --input {TRAINING_FILE} --vocab-size {VOCAB_SIZE} --out …/{tokenizer_dir.name}")
    result = run_command("train", "--input", str(TRAINING_FILE), "--vocab-size", str(VOCAB_SIZE),
                         "--out", str(tokenizer_dir))
    for line in (result.stderr + result.stdout).splitlines():
        print(f"   {line.replace(str(workdir) + '/', '…/')}")
    print("\n   · main lee los argumentos y llama a run_train.")
    print("   · run_train llama a train_bpe (PR #7) pasándole print_training_progress como on_progress:")
    print("     el entrenamiento la llama tras cada fusión y ella solo imprime cada 1000.")
    print("   · Al terminar, run_train crea un Tokenizer con el resultado y llama a .save().")

    # ------------------------------------------------------------------ B
    print_block("B", "QUÉ QUEDÓ EN EL DISCO (formato GPT-2)")
    print_station("B1", "build_gpt2_byte_to_character → BYTE_TO_CHARACTER",
                  "los 256 bytes", "un carácter visible para cada uno")
    for byte in (116, 104, 101, 32, 10, 195, 177):
        print(f"   byte {byte:>3} {bytes([byte])!r:8} → {BYTE_TO_CHARACTER[byte]!r}")
    print("   (los visibles se quedan igual; el espacio se disfraza de «Ġ», el salto de línea de «Ċ»;")
    print("    195 y 177 son los dos bytes de «ñ»)")

    print_station("B2", "Tokenizer.save → save_vocab_and_merges → piece_to_visible_text",
                  "vocabulario (id → bytes) y fusiones (pares de bytes)", "dos ficheros de texto")
    for piece in (b" the", b"Lily", b"\n"):
        print(f"   piece_to_visible_text({piece!r:9}) → {show(piece)!r}")
    vocab_json = json.loads((tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
    print("\n   vocab.json (algunas entradas):")
    for visible_text in ("t", "<|endoftext|>", "Ġt", "he", "Ġthe", "Lily"):
        print(f"     {visible_text!r:16}: {vocab_json[visible_text]}")
    print("\n   merges.txt (primeras líneas; el orden de las líneas es el rango):")
    for rank, line in enumerate((tokenizer_dir / "merges.txt").read_text(encoding="utf-8").splitlines()[:5]):
        print(f"     {line!r:16}" + ("" if rank == 0 else f"  ← rango #{rank - 1}"))

    # ------------------------------------------------------------------ C
    print_block("C", "CARGAR (from_dir)")
    print_station("C1", "Tokenizer.from_dir → load_vocab_and_merges → visible_text_to_piece",
                  "la carpeta", "vocabulario y fusiones otra vez como bytes")
    for visible_text in ("Ġthe", "Lily", "Ċ"):
        print(f"   visible_text_to_piece({visible_text!r:7}) → {visible_text_to_piece(visible_text)!r}")
    tokenizer = Tokenizer.from_dir(tokenizer_dir)
    print(f"   cargado: {len(tokenizer.vocab)} piezas, {len(tokenizer.merges)} fusiones")

    print_station("C2", "Tokenizer.__init__", "vocabulario + fusiones",
                  "tres tablas de consulta rápida")
    the_piece = b" the"
    first_merges = list(tokenizer.merge_rank.items())[:3]
    print(f"   id_by_piece       (pieza → id):   {show(the_piece)!r} → {tokenizer.id_by_piece[the_piece]}")
    print("   merge_rank        (fusión → rango): " + ", ".join(
        f"{show(left)}+{show(right)} → #{rank}" for (left, right), rank in first_merges) + ", …")
    print(f"   ids_by_pretoken   (memoria de palabras): {tokenizer.ids_by_pretoken} (vacía al empezar)")

    # ------------------------------------------------------------------ D
    print_block("D", "CODIFICAR UNA FRASE (encode)")
    print(f"   ENTRADA: {text!r}")
    print_station("D1", "encode → split_on_special_tokens (PR #7)", "la frase", "trozos; las marcas aparte")
    chunks = split_on_special_tokens(text, tokenizer.special_tokens)
    for chunk in chunks:
        if chunk in tokenizer.special_token_set:
            print(f"   {chunk!r:28} → es una marca: encode la cambia directamente por {tokenizer.id_by_piece[chunk.encode()]}")
        else:
            print(f"   {chunk!r}")

    print_station("D2", "encode → pretokenize (PR #7)", "cada trozo normal", "palabras")
    pretokens = []
    for chunk in chunks:
        if chunk not in tokenizer.special_token_set:
            pieces = pretokenize(chunk)
            pretokens.extend(pieces)
            print(f"   {chunk!r:28} → {[piece.replace(' ', 'Ġ') for piece in pieces]}")

    print_station("D3", "encode_pretoken → split_into_bytes (PR #7) → apply_merges",
                  "una palabra", "sus piezas finales (y se guarda en la memoria)")
    already_seen = set()
    for pretoken in pretokens:
        label = pretoken.replace(" ", "Ġ")
        if pretoken in already_seen:
            print(f"   «{label}»  ya está en ids_by_pretoken → se reutiliza sin recalcular\n")
            continue
        already_seen.add(pretoken)
        word = split_into_bytes(pretoken)
        print(f"   «{label}»  split_into_bytes → {show_word(word)}")
        while len(word) > 1:
            known_pairs = [pair for pair in adjacent_pairs(word) if pair in tokenizer.merge_rank]
            if not known_pairs:
                break
            earliest = min(known_pairs, key=tokenizer.merge_rank.__getitem__)
            candidates = ", ".join(f"{show(left)}+{show(right)}#{tokenizer.merge_rank[(left, right)]}"
                                   for left, right in sorted(known_pairs, key=tokenizer.merge_rank.__getitem__))
            word = merge_pair_in_word(word, earliest)
            print(f"      apply_merges: candidatas [{candidates}] → aplica #{tokenizer.merge_rank[earliest]} → {show_word(word)}")
        assert word == tokenizer.apply_merges(split_into_bytes(pretoken))
        print()
    print("   (apply_merges usa adjacent_pairs y merge_pair_in_word del PR #7;")
    print("    elige siempre la candidata de rango más bajo = la que se aprendió antes)")

    print_station("D4", "encode_pretoken → id_by_piece", "piezas finales", "números")
    token_ids = tokenizer.encode(text)
    for token_id in token_ids:
        print(f"   {show(tokenizer.vocab[token_id]):16} → {token_id}")
    print(f"\n   memoria tras encode: {len(tokenizer.ids_by_pretoken)} palabras distintas guardadas "
          f"({sorted(p.replace(' ', 'Ġ') for p in tokenizer.ids_by_pretoken)})")
    print(f"\n   PRODUCTO de encode: {token_ids}")

    # ------------------------------------------------------------------ E
    print_block("E", "DECODIFICAR (decode)")
    print_station("E1", "decode", "los números", "la frase")
    print(f"   1. ¿todos existen en el vocabulario? sí")
    print(f"   2. cada número → sus bytes: {[tokenizer.vocab[token_id] for token_id in token_ids]}")
    all_bytes = b"".join(tokenizer.vocab[token_id] for token_id in token_ids)
    print(f"   3. pegarlos:               {all_bytes!r}")
    decoded = tokenizer.decode(token_ids)
    print(f"   4. leerlos como UTF-8:     {decoded!r}")
    print(f"   ¿idéntico a la entrada? {'sí' if decoded == text else 'NO'}")
    print(f"\n   Casos raros: decode([195]) → {tokenizer.decode([195])!r} (medio carácter: «�» en vez de fallar)")
    try:
        tokenizer.decode([999999])
    except ValueError as error:
        print(f"                decode([999999]) → ValueError: {error}")

    # ------------------------------------------------------------------ F
    print_block("F", "LO MISMO DESDE LA TERMINAL")
    print_station("F1", "main → build_argument_parser → run_encode", "una frase", "números y piezas")
    encoded = run_command("encode", "--tokenizer", str(tokenizer_dir), text)
    print(f"   $ python -m llm.tokenizer encode --tokenizer …/{tokenizer_dir.name} {text!r}")
    for line in encoded.stdout.splitlines():
        print(f"   {line}")

    print_station("F2", "main → build_argument_parser → run_decode", "números", "la frase")
    ids_as_text = encoded.stdout.splitlines()[0].split()
    decoded_by_command = run_command("decode", "--tokenizer", str(tokenizer_dir), *ids_as_text)
    print(f"   $ python -m llm.tokenizer decode --tokenizer …/{tokenizer_dir.name} {' '.join(ids_as_text)}")
    print(f"   {decoded_by_command.stdout.rstrip()}")

    print_station("F3", "main (captura de errores)", "un fichero que no existe", "mensaje claro y código 1")
    failed = run_command("train", "--input", "no-existe.txt", "--vocab-size", "300", "--out", str(workdir / "x"))
    print(f"   $ python -m llm.tokenizer train --input no-existe.txt …")
    print(f"   {failed.stderr.strip()}   (código de salida: {failed.returncode})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary_folder:
        run_factory(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_TEXT, Path(temporary_folder))

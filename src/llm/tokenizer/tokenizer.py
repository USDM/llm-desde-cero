"""Usar un vocabulario BPE ya entrenado: texto → números → texto.

Codificar repite, para cada palabra, lo que hizo el entrenamiento, pero sin contar nada:
las fusiones ya están decididas. Se aplican en el orden en que se aprendieron (su
«rango»): primero la 0, luego la 1… Así una frase nueva se parte exactamente igual que
se partían esas mismas palabras durante el entrenamiento.
"""

from collections.abc import Sequence
from pathlib import Path

from llm.tokenizer.bpe import (
    DEFAULT_SPECIAL_TOKENS,
    Merge,
    Word,
    adjacent_pairs,
    merge_pair_in_word,
    pretokenize,
    split_into_bytes,
    split_on_special_tokens,
)
from llm.tokenizer.gpt2_format import load_vocab_and_merges, save_vocab_and_merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: Sequence[Merge],
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self.vocab = vocab
        self.merges = list(merges)
        self.special_tokens = list(special_tokens)

        # Diccionario inverso: pieza → id, para el último paso de encode.
        self.id_by_piece: dict[bytes, int] = {piece: token_id for token_id, piece in vocab.items()}
        # Rango de cada fusión: cuanto más bajo, antes se aprendió y antes se aplica.
        self.merge_rank: dict[Merge, int] = {merge: rank for rank, merge in enumerate(self.merges)}
        self.special_token_set = set(self.special_tokens)
        # Las palabras se repiten muchísimo: « the» se codifica una vez y se recuerda.
        self.ids_by_pretoken: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    # Texto → números
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for chunk in split_on_special_tokens(text, self.special_tokens):
            if chunk in self.special_token_set:
                token_ids.append(self.id_by_piece[chunk.encode("utf-8")])
                continue
            for pretoken in pretokenize(chunk):
                token_ids.extend(self.encode_pretoken(pretoken))
        return token_ids

    def encode_pretoken(self, pretoken: str) -> list[int]:
        """Una palabra → sus ids, recordando el resultado para la próxima vez."""
        if pretoken not in self.ids_by_pretoken:
            pieces = self.apply_merges(split_into_bytes(pretoken))
            self.ids_by_pretoken[pretoken] = [self.id_by_piece[piece] for piece in pieces]
        return self.ids_by_pretoken[pretoken]

    def apply_merges(self, word: Word) -> Word:
        """Fusiona, mientras se pueda, la pareja presente con el rango más bajo.

        (b" ", b"t", b"h", b"e") → (b" the",) si el vocabulario aprendió esas fusiones.
        """
        while len(word) > 1:
            known_pairs = [pair for pair in adjacent_pairs(word) if pair in self.merge_rank]
            if not known_pairs:
                break  # ninguna pareja de esta palabra se aprendió: ya no se puede fusionar más
            earliest_learned_pair = min(known_pairs, key=self.merge_rank.__getitem__)
            word = merge_pair_in_word(word, earliest_learned_pair)
        return word

    # ------------------------------------------------------------------
    # Números → texto
    # ------------------------------------------------------------------

    def decode(self, token_ids: Sequence[int]) -> str:
        unknown_ids = [token_id for token_id in token_ids if token_id not in self.vocab]
        if unknown_ids:
            raise ValueError(f"Ids que no están en el vocabulario: {unknown_ids}")
        all_bytes = b"".join(self.vocab[token_id] for token_id in token_ids)
        # Un id suelto puede ser medio carácter (p. ej. el primer byte de una «ñ»):
        # en vez de fallar, se muestra «�» (regla R4).
        return all_bytes.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Disco
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """Escribe vocab.json y merges.txt en formato GPT-2."""
        save_vocab_and_merges(Path(directory), self.vocab, self.merges)

    @classmethod
    def from_dir(
        cls,
        directory: str | Path,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> "Tokenizer":
        """Carga vocab.json y merges.txt en formato GPT-2."""
        vocab, merges = load_vocab_and_merges(Path(directory))
        return cls(vocab, merges, special_tokens)

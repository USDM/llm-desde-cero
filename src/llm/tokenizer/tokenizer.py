"""Usar un vocabulario BPE ya entrenado: texto → números → texto.

Pendiente de implementar en TK-tokenizador-bpe-3.
"""

from collections.abc import Sequence
from pathlib import Path

from llm.tokenizer.bpe import DEFAULT_SPECIAL_TOKENS, Merge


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

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("TK-tokenizador-bpe-3")

    def decode(self, token_ids: Sequence[int]) -> str:
        raise NotImplementedError("TK-tokenizador-bpe-3")

    def save(self, directory: str | Path) -> None:
        """Escribe vocab.json y merges.txt en formato GPT-2."""
        raise NotImplementedError("TK-tokenizador-bpe-3")

    @classmethod
    def from_dir(
        cls,
        directory: str | Path,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> "Tokenizer":
        """Carga vocab.json y merges.txt en formato GPT-2."""
        raise NotImplementedError("TK-tokenizador-bpe-3")

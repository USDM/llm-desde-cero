"""Tokenizador BPE a nivel de bytes, escrito desde cero (fase 1, clase 1).

- `bpe.py`: cortar el texto en palabras y aprender las fusiones (entrenar).
- `tokenizer.py`: usar esas fusiones para ir de texto a números y de vuelta.
- `__main__.py`: los comandos `train`, `encode` y `decode`.
"""

from llm.tokenizer.bpe import train_bpe
from llm.tokenizer.tokenizer import Tokenizer

__all__ = ["Tokenizer", "train_bpe"]

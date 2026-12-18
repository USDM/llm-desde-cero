"""El Transformer, escrito desde cero (fase 2, clases 2–3).

- `layers.py`: Linear, Embedding, RMSNorm, softmax, SwiGLU.
- `attention.py`: RoPE y atención causal multi-cabeza.
- `transformer.py`: bloque, modelo completo y su configuración.
- `generation.py`: continuar un texto token a token.

Regla de la FEAT: aquí no se usan las piezas hechas de PyTorch (nn.Linear, F.softmax…);
solo tensores, nn.Parameter, nn.Module y el cálculo automático de gradientes.
"""

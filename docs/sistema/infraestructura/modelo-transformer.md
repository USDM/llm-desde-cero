# Modelo Transformer (estilo Llama, escrito desde cero)

> Fuente: [modelo-transformer.yaml](./modelo-transformer.yaml). Si algo no cuadra, manda el YAML.

_Promesa escrita antes del código (TK-transformer-2)._

Las piezas del modelo, escritas por nosotros sin usar las versiones hechas de PyTorch. Las
capas básicas empiezan con pesos al azar de tamaño controlado, normalizan en precisión
completa y calculan probabilidades sin desbordarse con números grandes.

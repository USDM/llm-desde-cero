# Optimización (medir el error y corregir los pesos)

> Fuente: [optimizacion.yaml](./optimizacion.yaml). Si algo no cuadra, manda el YAML.

_Promesa escrita antes del código (TK-transformer-5)._

El modelo aprende repitiendo tres cosas: mide cuánto se equivoca (la pérdida), calcula hacia
dónde mover cada peso y lo mueve un poco (AdamW), con pasos que crecen al principio y se
hacen pequeños al final, y sin que ningún paso sea desproporcionado.

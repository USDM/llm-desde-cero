# Guía — Entrenar en una GPU alquilada (fase 3)

Esta guía lleva de «no tengo GPU» a «tengo los modelos en casa y la máquina está **apagada**».
El tope de la fase es 25 USD; lo previsto son **unos 2–3 USD**.

> **La regla de oro:** al terminar, **Terminate** (no solo Stop). Una máquina encendida cobra aunque no haga nada.

## 0. Antes de alquilar (en casa, gratis)

- [ ] Los PRs 1–4 de la fase 3 están mergeados.
- [ ] `uv run pytest` en verde.
- [ ] El ensayo funciona en casa:
  ```bash
  DEVICE=cpu bash scripts/gpu/prueba_humo.sh
  ENSAYO=1 DEVICE=cpu bash scripts/gpu/barrido.sh todo
  ```
- [ ] Existen `tokenizers/tinystories-10k/` (vocab.json y merges.txt) y `runs/tiny/`, el modelo de la CPU, para comparar al final.

## 1. Cuenta y tope de gasto (RunPod)

1. Crea una cuenta en https://www.runpod.io.
2. **Billing → Add credits: 10 USD.** RunPod es **prepago**: el saldo hace de tope duro, porque si se acaba, la máquina se para. Así nunca se gastará más de lo cargado.
3. **Settings → SSH Public Keys**: pega la clave pública de la máquina desde la que vas a trabajar. Para usar esta máquina de casa, la clave es la que sale con `cat ~/.ssh/id_ed25519.pub`; si no existe, créala con `ssh-keygen -t ed25519`.

(Con Lambda los pasos son parecidos, pero se paga con tarjeta, sin prepago. Por eso recomendamos RunPod.)

## 2. Alquilar la máquina

1. **Pods → Deploy.**
2. GPU: **RTX 4090** (24 GB). Si no hay, vale una **L40S**, **A6000** o **L4**. No sirve una T4, porque no tiene bf16.
3. Plantilla: **RunPod PyTorch** (trae el driver de NVIDIA y Python).
4. Disco: **Container 20 GB · Volume 50 GB**. Los cuentos ocupan 2,2 GB, los tokens 1,1 GB y los checkpoints unos 3 GB.
5. **Deploy On-Demand.** Apunta el precio por hora que muestra: _____ USD/h.
6. Cuando esté «Running»: **Connect → SSH over exposed TCP**. Copia el comando, que tiene esta forma:
   `ssh root@IP -p PUERTO -i ~/.ssh/id_ed25519`

Anota **la hora de inicio**: _____.

## 3. Subir el código (desde casa)

El repositorio es privado, así que en vez de clonarlo se copia con `rsync`. No se suben los datos ni los entrenamientos, pero **sí el tokenizador**:

```bash
cd ~/projects/llm-desde-cero
rsync -az -e "ssh -p PUERTO -i ~/.ssh/id_ed25519" \
  --exclude .venv --exclude data --exclude runs --exclude .git --exclude __pycache__ \
  ./ root@IP:/workspace/llm-desde-cero/
```

## 4. Preparar la máquina (en la GPU, ≈ 5 min)

```bash
ssh root@IP -p PUERTO -i ~/.ssh/id_ed25519
tmux new -s fase3           # si se corta la conexión, el trabajo sigue; para volver: tmux attach -t fase3
cd /workspace/llm-desde-cero
bash scripts/gpu/preparar_maquina.sh
```

El script se encarga de todo esto:
- comprueba la GPU;
- instala uv, las dependencias y **torch con CUDA**;
- descarga los 2,2 GB de cuentos;
- prepara los tokens.

Debe terminar con `541.622.501 tokens de entrenamiento · 272.228 de validación`, los mismos que en casa.

## 5. Prueba de humo (≈ 3 min)

```bash
bash scripts/gpu/prueba_humo.sh
```

La prueba hace tres cosas:
- compara 20 pasos de un modelo diminuto en la GPU (bf16) con los mismos 20 pasos en la CPU;
- mide la velocidad del modelo L con y sin `--compile`;
- estima el tiempo y el coste de todo.

**Solo si termina en `✓ OK, puedes lanzar`** se pasa al punto 6. Si dice `✗`, no lances nada: copia la salida y para la máquina (punto 9).

## 6. Barrido y ley de escala (≈ 1–2 h, según la velocidad medida)

```bash
bash scripts/gpu/barrido.sh todo 2>&1 | tee runs/barrido.log
```

El script hace, en orden:
1. 12 entrenamientos cortos del tamaño S: 4 learning rates × 3 lotes, 20 M tokens cada uno.
2. Elige el de menor pérdida de validación y lo apunta en `resultados/mejor.env`.
3. Entrena los 4 tamaños (XS, S, M y L) con ese learning rate, ese lote y 20 tokens por parámetro.

El último, **escala-L**, es el modelo final de la fase.

Para mirar cómo va desde otra ventana: `tail -f runs/barrido.log`. Puedes cerrar el portátil: el entrenamiento sigue dentro de tmux.

## 7. Descargar los resultados (desde casa)

```bash
cd ~/projects/llm-desde-cero
rsync -az -e "ssh -p PUERTO -i ~/.ssh/id_ed25519" root@IP:/workspace/llm-desde-cero/resultados/ ./resultados/
rsync -az -e "ssh -p PUERTO -i ~/.ssh/id_ed25519" root@IP:/workspace/llm-desde-cero/runs/escala-L ./runs/
rsync -az -e "ssh -p PUERTO -i ~/.ssh/id_ed25519" root@IP:/workspace/llm-desde-cero/runs/barrido.log ./runs/
```

- [ ] `resultados/barrido.json`, `resultados/escala.json` y `resultados/mejor.env` están en casa.
- [ ] `runs/escala-L/step_*.pt` está en casa (≈ 1,3 GB).

## 8. Comprobar en casa ANTES de apagar (≈ 2 min)

```bash
uv run python -m llm.generate --run runs/escala-L --prompt "Once upon a time" --device cpu
uv run python -m llm.evaluate --run runs/escala-L --window 128 --device cpu --steps $(ls runs/escala-L | sed -n 's/step_0*\([0-9]\+\)\.pt/\1/p' | sort -n | tail -1)
```

Si los dos funcionan en casa, ya no hace falta la máquina.

## 9. APAGAR

1. En RunPod: **Pods → (tu pod) → Stop → Terminate.** Stop solo para la GPU; Terminate borra la máquina y deja de cobrar también el disco.
2. Comprueba en **Billing** que no queda ningún pod activo.
3. Apunta: hora de fin _____ · horas _____ · gasto según Billing _____ USD.

## Qué cuesta cada cosa (estimación con una RTX 4090 a ~0,7 USD/h)

| Paso | Tiempo | Coste |
|---|---|---|
| Preparar la máquina | ≈ 5 min | 0,06 USD |
| Prueba de humo | ≈ 3 min | 0,04 USD |
| Barrido (12 × 20 M tokens) | ≈ 20–40 min | 0,25–0,50 USD |
| Ley de escala (XS + S + M + L) | ≈ 1–2 h | 0,70–1,40 USD |
| Descargar y comprobar | ≈ 10 min | 0,12 USD |
| **Total** | **≈ 2–3 h** | **≈ 1,5–2,5 USD** |

Los tiempos reales salen de la prueba de humo, que los imprime antes de lanzar nada.

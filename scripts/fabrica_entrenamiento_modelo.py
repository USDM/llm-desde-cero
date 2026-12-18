"""La fábrica del entrenamiento con TinyStories (TK-transformer-6).

    texto → split_into_stories → prepare_token_files (train.npy / val.npy) → load_tokens
          → get_batch → train_one_step → estimate_validation_loss → save/load_checkpoint
          → y el entrenamiento real de 15 minutos (leído de runs/tiny/metrics.jsonl)

`compute()` devuelve todo lo intermedio (lo usa scripts/visual_entrenamiento.py).

Uso:  uv run python scripts/fabrica_entrenamiento_modelo.py [carpeta_del_entrenamiento]
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from llm.model.layers import softmax
from llm.model.transformer import ModelConfig, TransformerLM
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text
from llm.training.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from llm.training.data import get_batch, load_tokens, prepare_token_files, split_into_stories
from llm.training.loop import TrainingSettings, estimate_validation_loss, train_one_step
from llm.training.optimizer import AdamW, cosine_learning_rate

ROOT = Path(__file__).parent.parent
TOKENIZER_DIR = ROOT / "tokenizers" / "tinystories-10k"
DATA_DIR = ROOT / "data" / "tinystories-valid"
SMALL_TEXT = "Once upon a time, there was a cat.<|endoftext|>Lily had a red ball.<|endoftext|>Tom ran fast.<|endoftext|>"


def compute(run_dir: Path) -> dict:
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[int(token_id)]).replace("Ġ", "␣").replace("Ċ", "⏎")

    # 1. Partir en cuentos y preparar (con un texto pequeño, para verlo entero).
    stories = split_into_stories(SMALL_TEXT)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "cuentos.txt"
        source.write_text(SMALL_TEXT, encoding="utf-8")
        small_counts = prepare_token_files(TOKENIZER_DIR, source, Path(folder) / "datos", validation_fraction=0.34)
        small_train = np.load(Path(folder) / "datos" / "train.npy")
        small_validation = np.load(Path(folder) / "datos" / "val.npy")

    # 2. Los datos de verdad.
    train_tokens = load_tokens(DATA_DIR / "train.npy")
    validation_tokens = load_tokens(DATA_DIR / "val.npy")

    # 3. Un lote, con un generador con semilla fija.
    generator = torch.Generator().manual_seed(0)
    inputs, targets = get_batch(train_tokens, batch_size=2, context_length=8, generator=generator)
    start = int(torch.randint(0, len(train_tokens) - 8, (2,), generator=torch.Generator().manual_seed(0))[0])

    # 4-6. Un paso de verdad con el modelo real, validación y guardar/cargar.
    torch.manual_seed(0)
    config = ModelConfig()
    model = TransformerLM(config)
    settings = TrainingSettings()
    optimizer = AdamW(model.parameters(), learning_rate=settings.max_learning_rate, weight_decay=settings.weight_decay)
    step_generator = torch.Generator().manual_seed(0)
    validation_before = estimate_validation_loss(model, validation_tokens, batch_size=8, number_of_batches=2)
    # Rehacer el lote del primer paso con una copia del generador, para seguir un par de tokens.
    replay_generator = torch.Generator(); replay_generator.set_state(step_generator.get_state())
    replay_start = int(torch.randint(0, len(train_tokens) - config.context_length, (settings.batch_size,), generator=replay_generator)[0])
    replay_generator.set_state(step_generator.get_state())
    batch_inputs, batch_targets = get_batch(train_tokens, settings.batch_size, config.context_length, replay_generator)
    with torch.no_grad():
        batch_probabilities = softmax(model(batch_inputs), dim=-1)
        correct = batch_probabilities.gather(-1, batch_targets.unsqueeze(-1)).squeeze(-1)  # (lote, posiciones)
        per_token_losses = -torch.log(correct)
    pair = {"inicio": replay_start, "indice_x": replay_start, "indice_y": replay_start + 1,
            "x": [int(batch_inputs[0, 0]), show(batch_inputs[0, 0])], "y": [int(batch_targets[0, 0]), show(batch_targets[0, 0])],
            "p": round(correct[0, 0].item(), 8), "menos_log": round(per_token_losses[0, 0].item(), 5),
            "n_terminos": per_token_losses.numel(), "media": round(per_token_losses.mean().item(), 5),
            "primeros_terminos": [round(v, 4) for v in per_token_losses[0, :6].tolist()],
            "tokens_alrededor": [[int(t), show(t)] for t in train_tokens[replay_start:replay_start + 6]]}
    first_loss = train_one_step(model, optimizer, train_tokens, settings, 0, step_generator)
    second_loss = train_one_step(model, optimizer, train_tokens, settings, 1, step_generator)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "step_000002.pt"
        save_checkpoint(path, model, optimizer, 2, step_generator)
        saved = read_checkpoint(path)
        size_mb = path.stat().st_size / 1e6
        restored_model, restored_generator = TransformerLM(config), torch.Generator()
        restored_optimizer = AdamW(restored_model.parameters())
        restored_step = load_checkpoint(path, restored_model, restored_optimizer, restored_generator)
        same_weights = all(torch.equal(a, b) for a, b in zip(model.parameters(), restored_model.parameters()))

    # 7. El entrenamiento real.
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()] if (run_dir / "metrics.jsonl").exists() else []
    trained = None
    checkpoints = sorted(run_dir.glob("step_*.pt"))
    if checkpoints:
        sentence = "Once upon a time, there was a little"
        ids = tokenizer.encode(sentence)
        predictions = {}
        for label, checkpoint in (("antes", checkpoints[0]), ("despues", checkpoints[-1])):
            trained_model = TransformerLM(ModelConfig(**read_checkpoint(checkpoint)["config"]))
            trained_model.load_state_dict(read_checkpoint(checkpoint)["model"])
            with torch.no_grad():
                probabilities = softmax(trained_model(torch.tensor([ids])), dim=-1)[0, -1]
            top = probabilities.topk(5)
            predictions[label] = [[show(i), round(p, 5)] for p, i in zip(top.values.tolist(), top.indices.tolist())]
        trained = {"frase": sentence, "predicciones": predictions, "primer_checkpoint": checkpoints[0].name, "ultimo_checkpoint": checkpoints[-1].name}

    return {
        "texto_pequeno": SMALL_TEXT, "cuentos": stories, "cuentas_pequenas": list(small_counts),
        "train_pequeno": [show(t) for t in small_train], "val_pequeno": [show(t) for t in small_validation],
        "tokens_train": len(train_tokens), "tokens_val": len(validation_tokens), "dtype": str(train_tokens.dtype),
        "mb_train": round(train_tokens.nbytes / 1e6, 1), "primeros_tokens": [[int(t), show(t)] for t in train_tokens[:12]],
        "lote_inicio": start, "lote_entradas": [[show(t) for t in row] for row in inputs.tolist()],
        "lote_objetivos": [[show(t) for t in row] for row in targets.tolist()],
        "lote_ids_entradas": inputs.tolist(), "lote_ids_objetivos": targets.tolist(),
        "ajustes": {k: v for k, v in vars(settings).items()}, "contexto": config.context_length,
        "lr_paso0": cosine_learning_rate(0, 1e-3, 1e-4, 100, 800), "lr_paso1": cosine_learning_rate(1, 1e-3, 1e-4, 100, 800),
        "perdida_paso1": round(first_loss, 4), "perdida_paso2": round(second_loss, 4), "validacion_inicial": round(validation_before, 4),
        "checkpoint": {"claves": list(saved.keys()), "mb": round(size_mb, 1), "paso": restored_step, "pesos_iguales": same_weights},
        "metricas": metrics, "entrenado": trained, "par": pair,
    }


def print_factory(data: dict) -> None:
    print("━━ Estación 1 · split_into_stories + prepare_token_files (texto pequeño, para verlo entero)")
    for story in data["cuentos"]:
        print(f"   cuento: {story!r}")
    print(f"   → entrenamiento {data['cuentas_pequenas'][0]} tokens: {' '.join(data['train_pequeno'])}")
    print(f"   → validación {data['cuentas_pequenas'][1]} tokens: {' '.join(data['val_pequeno'])}")

    print("\n━━ Estación 2 · load_tokens (TinyStories de verdad, sin cargarlo entero: memmap)")
    train_count, validation_count = f"{data['tokens_train']:,}".replace(",", "."), f"{data['tokens_val']:,}".replace(",", ".")
    print(f"   train.npy: {train_count} tokens ({data['dtype']}, {data['mb_train']} MB) · val.npy: {validation_count} tokens")
    print("   primeros: " + " ".join(f"{t}={w}" for t, w in data["primeros_tokens"]))

    print("\n━━ Estación 3 · get_batch(lote=2, contexto=8)")
    for row, (inp, tgt) in enumerate(zip(data["lote_entradas"], data["lote_objetivos"])):
        print(f"   fila {row} entradas : {' | '.join(inp)}")
        print(f"   fila {row} objetivos: {' | '.join(tgt)}   (las mismas, desplazadas una)")

    a = data["ajustes"]
    print("\n━━ Estación 4 · train_one_step (modelo real, 3,4 M parámetros)")
    print(f"   lote {a['batch_size']} × contexto {data['contexto']} = {a['batch_size'] * data['contexto']} tokens por paso")
    print(f"   paso 0: lr {data['lr_paso0']} → pérdida {data['perdida_paso1']} · paso 1: lr {data['lr_paso1']} → pérdida {data['perdida_paso2']}")

    print("\n━━ Estación 5 · estimate_validation_loss (siempre los mismos lotes de cuentos no vistos)")
    print(f"   antes de entrenar: {data['validacion_inicial']}  (≈ ln 10000 = 9,21)")

    c = data["checkpoint"]
    print("\n━━ Estación 6 · save_checkpoint / load_checkpoint")
    print(f"   guarda: {c['claves']} · {c['mb']} MB · al cargar: paso {c['paso']}, ¿pesos idénticos? {c['pesos_iguales']}")

    print("\n━━ Estación 7 · el entrenamiento real (runs/tiny/metrics.jsonl)")
    for record in data["metricas"]:
        if "val_loss" in record:
            train = f"pérdida {record['loss']:.4f} · " if "loss" in record else ""
            speed = f" · {record['tokens_per_s']} tokens/s · {record['elapsed_s']} s" if "tokens_per_s" in record else ""
            print(f"   paso {record['step']:4d} · {train}validación {record['val_loss']:.4f}{speed}")
    if data["entrenado"]:
        t = data["entrenado"]
        print(f"   «{t['frase']}» → la siguiente más probable:")
        for label in ("antes", "despues"):
            print(f"     {label:7}: " + ", ".join(f"{w!r} {p * 100:.1f} %" for w, p in t["predicciones"][label]))


if __name__ == "__main__":
    print_factory(compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "tiny"))

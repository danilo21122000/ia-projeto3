"""Experimento MNIST: preparação, treinamento, seleção, teste e figuras.

Execute com o Python do ambiente virtual; veja README.md.
O teste não é usado por prepare/check/train para inferência ou seleção.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("mlp_a", "mlp_b", "mlp_c", "cnn")
LABELS = {"mlp_a": "MLP A", "mlp_b": "MLP B", "mlp_c": "MLP C", "cnn": "CNN"}
SETTINGS = dict(epochs=10, batch_size=64, eval_batch_size=512, lr=0.01,
                momentum=0.9, threads=4, split_seed=42, seeds=[17, 29, 43],
                representative_seed=17, train_size=50000, validation_size=10000,
                test_size=10000, criterion="CrossEntropyLoss", device="cpu")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(SETTINGS["threads"])
    torch.use_deterministic_algorithms(True)


def make_model(name):
    widths = {"mlp_a": [784, 128, 10], "mlp_b": [784, 256, 10],
              "mlp_c": [784, 128, 64, 10]}
    if name in widths:
        layers = [nn.Flatten()]
        pairs = list(zip(widths[name][:-1], widths[name][1:]))
        for index, (left, right) in enumerate(pairs):
            layers.append(nn.Linear(left, right))
            if index < len(pairs) - 1:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    if name != "cnn":
        raise ValueError(f"Modelo desconhecido: {name}")
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
        nn.Linear(400, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_metrics(y, predictions):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if y.shape != predictions.shape or not np.isin(y, np.arange(10)).all():
        raise ValueError("Rótulos ou dimensões inválidos")
    if not np.isin(predictions, np.arange(10)).all():
        raise ValueError("Predições fora das dez classes")
    cm = confusion_matrix(y, predictions, labels=np.arange(10))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, labels=np.arange(10), average="macro", zero_division=0)
    # Checagem independente a partir das contagens, incluindo classes sem previsão.
    np.testing.assert_array_equal(cm, np.bincount(10*y+predictions, minlength=100).reshape(10, 10))
    diagonal = np.diag(cm)
    p = np.divide(diagonal, cm.sum(0), out=np.zeros(10), where=cm.sum(0) != 0)
    r = np.divide(diagonal, cm.sum(1), out=np.zeros(10), where=cm.sum(1) != 0)
    f = np.divide(2*p*r, p+r, out=np.zeros(10), where=p+r != 0)
    accuracy = accuracy_score(y, predictions)
    np.testing.assert_allclose([accuracy, precision, recall, f1],
                               [diagonal.sum()/len(y), p.mean(), r.mean(), f.mean()],
                               rtol=0, atol=1e-12)
    assert int(cm.sum()) == len(y)
    return dict(accuracy=float(accuracy), precision_macro=float(precision),
                recall_macro=float(recall), f1_macro=float(f1),
                confusion_matrix=cm.tolist(),
                per_class=classification_report(y, predictions, labels=np.arange(10),
                                                output_dict=True, zero_division=0))


def protocol_fingerprint(manifest):
    payload = {"settings": SETTINGS, "data": manifest,
               "source_sha256": digest(Path(__file__).read_bytes())}
    return digest(json.dumps(payload, sort_keys=True).encode())


def prepare(root, data_dir):
    results = root / "resultados"
    results.mkdir(parents=True, exist_ok=True)
    seed_all(42)
    original = MNIST(data_dir, train=True, download=True)
    official_test = MNIST(data_dir, train=False, download=True)
    assert original.data.shape == (60000, 28, 28)
    assert official_test.data.shape == (10000, 28, 28)
    labels = original.targets.numpy()
    assert np.array_equal(np.unique(labels), np.arange(10))
    train_idx, val_idx = train_test_split(np.arange(60000), train_size=50000,
                                         test_size=10000, random_state=42,
                                         stratify=labels)
    assert np.intersect1d(train_idx, val_idx).size == 0
    np.testing.assert_array_equal(np.sort(np.r_[train_idx, val_idx]), np.arange(60000))
    # Float64 reduz o erro no cálculo global das estatísticas de pré-processamento.
    training_pixels = original.data[train_idx].to(torch.float64).div_(255)
    mean, std = training_pixels.mean().item(), training_pixels.std(correction=0).item()
    assert 0 < mean < 1 and 0 < std < 1
    counts = lambda y: np.bincount(np.asarray(y), minlength=10).tolist()
    manifest = dict(settings=SETTINGS, normalization=dict(mean=mean, std=std,
                    scale="pixel/255", estimated_on="train_50000", ddof=0),
                    counts=dict(original_train=counts(labels), train=counts(labels[train_idx]),
                                validation=counts(labels[val_idx]),
                                test=counts(official_test.targets.numpy())),
                    train_indices_sha256=digest(train_idx.tobytes()),
                    validation_indices_sha256=digest(val_idx.tobytes()),
                    original_images_sha256=digest(original.data.numpy().tobytes()),
                    original_labels_sha256=digest(labels.tobytes()),
                    test_images_sha256=digest(official_test.data.numpy().tobytes()),
                    test_labels_sha256=digest(official_test.targets.numpy().tobytes()))
    existing = results / "dados.json"
    if existing.exists() and read_json(existing) != manifest:
        raise RuntimeError("Dados/preparo diferentes dos registrados; não sobrescrever resultados.")
    write_json(existing, manifest)
    np.savez_compressed(results / "indices.npz", train=train_idx, validation=val_idx)
    write_csv(results / "classes.csv", [dict(digit=i, **{k: v[i] for k, v in manifest["counts"].items()})
                                       for i in range(10)])
    print(f"DADOS VERIFICADOS: treino=50000 validação=10000 teste=10000; média={mean:.8f}; dp={std:.8f}", flush=True)


def load_training(root, data_dir):
    manifest = read_json(root / "resultados/dados.json")
    data = MNIST(data_dir, train=True, download=False)
    assert digest(data.data.numpy().tobytes()) == manifest["original_images_sha256"]
    assert digest(data.targets.numpy().tobytes()) == manifest["original_labels_sha256"]
    indices = np.load(root / "resultados/indices.npz")
    train_idx, val_idx = indices["train"], indices["validation"]
    assert digest(train_idx.tobytes()) == manifest["train_indices_sha256"]
    assert digest(val_idx.tobytes()) == manifest["validation_indices_sha256"]
    norm = manifest["normalization"]
    x = data.data.to(torch.float32).unsqueeze(1).div_(255).sub_(norm["mean"]).div_(norm["std"])
    return (x[train_idx], data.targets[train_idx], x[val_idx], data.targets[val_idx], manifest)


@torch.inference_mode()
def infer(model, x, y):
    model.eval()
    total = 0.0
    logits = []
    batch = SETTINGS["eval_batch_size"]
    for start in range(0, len(y), batch):
        scores = model(x[start:start+batch])
        assert scores.shape == (min(batch, len(y)-start), 10)
        assert torch.isfinite(scores).all()
        total += nn.functional.cross_entropy(scores, y[start:start+batch], reduction="sum").item()
        logits.append(scores.numpy())
    logits = np.concatenate(logits)
    return total/len(y), logits.argmax(1), logits


def smoke_check(root, data_dir):
    x, y, vx, vy, manifest = load_training(root, data_dir)
    assert x.shape == (50000, 1, 28, 28) and vx.shape == (10000, 1, 28, 28)
    assert abs(x.to(torch.float64).mean().item()) < 1e-6
    assert abs(x.to(torch.float64).std(correction=0).item()-1) < 1e-6
    expected = dict(mlp_a=101770, mlp_b=203530, mlp_c=109386, cnn=61706)
    for name in MODEL_NAMES:
        seed_all(17)
        model = make_model(name)
        assert parameter_count(model) == expected[name]
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        model.train()
        scores = model(x[:64])
        assert scores.shape == (64, 10)
        loss = nn.functional.cross_entropy(scores, y[:64])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
        model.eval()
        with torch.inference_mode():
            reference = model(vx[:64]).clone()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = make_model(name)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(reference, restored(vx[:64]), rtol=0, atol=0)
    calculate_metrics(np.arange(10), np.array([0, 0, 2, 2, 4, 5, 6, 7, 8, 8]))
    write_json(root / "resultados/checagem_inicial.json", dict(passed=True, checked_at=now(),
               protocol_sha256=protocol_fingerprint(manifest), checks=["split integrity",
               "train-only normalization", "shapes and parameters", "finite gradients",
               "optimizer updates weights", "checkpoint round trip", "metrics from counts"]))
    print("CHECAGENS INICIAIS APROVADAS", flush=True)


def train_one(root, name, seed, x, y, vx, vy, manifest):
    run = root / "resultados/execucoes" / f"{name}_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    fingerprint = protocol_fingerprint(manifest)
    record_path = run / "treino.json"
    if record_path.exists():
        old = read_json(record_path)
        if old["protocol_sha256"] != fingerprint:
            raise RuntimeError(f"Protocolo/código mudou: {run}; resultados antigos não serão reutilizados.")
        assert digest((run / "melhor.pt").read_bytes()) == old["checkpoint_sha256"]
        print(f"REUTILIZANDO {name}, semente {seed}: treino já concluído.", flush=True)
        return old
    seed_all(seed)
    model = make_model(name)
    optimizer = torch.optim.SGD(model.parameters(), lr=SETTINGS["lr"], momentum=SETTINGS["momentum"])
    generator = torch.Generator().manual_seed(seed+1000)
    loader = DataLoader(TensorDataset(x, y), batch_size=SETTINGS["batch_size"], shuffle=True,
                        generator=generator, num_workers=0)
    history, best_loss, update_seconds = [], float("inf"), 0.0
    start_fit = time.perf_counter()
    best_epoch, best_predictions_sha = None, None
    for epoch in range(1, SETTINGS["epochs"]+1):
        model.train()
        for batch_x, batch_y in loader:
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch_x), batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Perda não finita em {name}, {seed}, época {epoch}.")
            loss.backward()
            optimizer.step()
            update_seconds += time.perf_counter()-tick
        # As duas curvas usam os mesmos pesos ao final da época, em modo eval.
        train_loss, train_pred, _ = infer(model, x, y)
        val_loss, val_pred, _ = infer(model, vx, vy)
        assert np.isfinite([train_loss, val_loss]).all()
        row = dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                   train_accuracy=float((train_pred == y.numpy()).mean()),
                   validation_accuracy=float((val_pred == vy.numpy()).mean()))
        history.append(row)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_predictions_sha = digest(val_pred.tobytes())
            torch.save(model.state_dict(), run / "melhor.pt")
        print(f"{name:5s} seed={seed} época={epoch:02d}/10 treino={train_loss:.4f} "
              f"val={val_loss:.4f} acurácia_val={row['validation_accuracy']:.4%}", flush=True)
    fit_seconds = time.perf_counter()-start_fit
    model.load_state_dict(torch.load(run / "melhor.pt", weights_only=True))
    restored_loss, restored_pred, _ = infer(model, vx, vy)
    assert abs(restored_loss-best_loss) < 1e-12
    assert digest(restored_pred.tobytes()) == best_predictions_sha
    validation_metrics = calculate_metrics(vy.numpy(), restored_pred)
    if validation_metrics["accuracy"] < 0.90:
        raise RuntimeError("Validação abaixo de 90%: investigar antes de usar o teste.")
    result = dict(model=name, seed=seed, settings=SETTINGS, parameter_count=parameter_count(model),
                  best_epoch=best_epoch, best_validation_loss=best_loss,
                  validation_metrics=validation_metrics, history=history,
                  update_seconds=update_seconds, fit_seconds=fit_seconds,
                  checkpoint_restoration_verified=True, validation_predictions_sha256=best_predictions_sha,
                  checkpoint_sha256=digest((run / "melhor.pt").read_bytes()),
                  source_sha256=digest(Path(__file__).read_bytes()), protocol_sha256=fingerprint)
    write_json(record_path, result)
    write_csv(run / "historico.csv", history)
    return result


def train(root, data_dir):
    x, y, vx, vy, manifest = load_training(root, data_dir)
    fingerprint = protocol_fingerprint(manifest)
    check = read_json(root / "resultados/checagem_inicial.json")
    if not check["passed"] or check["protocol_sha256"] != fingerprint:
        raise RuntimeError("Execute check para verificar o protocolo atual.")
    records = [train_one(root, name, seed, x, y, vx, vy, manifest)
               for name in MODEL_NAMES for seed in SETTINGS["seeds"]]
    candidates = [dict(model=name, mean_best_validation_loss=float(np.mean([
        r["best_validation_loss"] for r in records if r["model"] == name])),
        parameter_count=next(r["parameter_count"] for r in records if r["model"] == name))
        for name in MODEL_NAMES if name != "cnn"]
    winner = min(candidates, key=lambda r: (r["mean_best_validation_loss"], r["parameter_count"]))
    selection = dict(selected_mlp=winner["model"], candidates=candidates, protocol_sha256=fingerprint,
                     representative_seed=17, seeds=SETTINGS["seeds"], test_used_for_selection=False,
                     run_records_sha256={f"{r['model']}_{r['seed']}": digest((root / "resultados/execucoes" /
                        f"{r['model']}_{r['seed']}" / "treino.json").read_bytes()) for r in records})
    path = root / "resultados/selecao_congelada.json"
    if path.exists():
        old = read_json(path)
        assert {k: v for k, v in old.items() if k != "frozen_at"} == selection
    else:
        write_json(path, dict(**selection, frozen_at=now()))
    print(f"SELEÇÃO CONGELADA: {winner['model']} (sem consultar o teste)", flush=True)


def evaluate(root, data_dir):
    seed_all(42)
    results = root / "resultados"
    selection_path = results / "selecao_congelada.json"
    selection = read_json(selection_path)
    selection_sha = digest(selection_path.read_bytes())
    manifest = read_json(results / "dados.json")
    assert selection["protocol_sha256"] == protocol_fingerprint(manifest)
    audit_path = results / "auditoria_teste.json"
    if audit_path.exists():
        assert read_json(audit_path)["selection_sha256"] == selection_sha
    else:
        write_json(audit_path, dict(first_test_evaluation_started_at=now(),
                   selection_frozen_at=selection["frozen_at"], selection_sha256=selection_sha))
    # O conjunto de teste só entra no fluxo de inferência após o congelamento acima.
    data = MNIST(data_dir, train=False, download=False)
    assert digest(data.data.numpy().tobytes()) == manifest["test_images_sha256"]
    assert digest(data.targets.numpy().tobytes()) == manifest["test_labels_sha256"]
    norm = manifest["normalization"]
    x = data.data.to(torch.float32).unsqueeze(1).div_(255).sub_(norm["mean"]).div_(norm["std"])
    y = data.targets.numpy()
    rows = []
    for name in MODEL_NAMES:
        for seed in SETTINGS["seeds"]:
            run = results / "execucoes" / f"{name}_{seed}"
            key = f"{name}_{seed}"
            assert digest((run / "treino.json").read_bytes()) == selection["run_records_sha256"][key]
            record = read_json(run / "treino.json")
            assert digest((run / "melhor.pt").read_bytes()) == record["checkpoint_sha256"]
            model = make_model(name)
            model.load_state_dict(torch.load(run / "melhor.pt", weights_only=True))
            loss, pred, logits = infer(model, x, data.targets)
            prediction_path = run / "predicoes_teste.npz"
            if prediction_path.exists():
                old = np.load(prediction_path)
                np.testing.assert_array_equal(old["predictions"], pred)
                np.testing.assert_array_equal(old["logits"], logits)
                np.testing.assert_array_equal(old["labels"], y)
            else:
                np.savez_compressed(prediction_path, labels=y, predictions=pred, logits=logits,
                                    indices=np.arange(10000))
            metrics = calculate_metrics(y, pred)
            write_json(run / "teste.json", dict(**metrics, loss=loss, model=name, seed=seed,
                       selection_sha256=selection_sha, predictions_sha256=digest(pred.tobytes())))
            rows.append(dict(model=name, seed=seed, parameter_count=record["parameter_count"],
                         best_epoch=record["best_epoch"], best_validation_loss=record["best_validation_loss"],
                         test_loss=loss, **{k: metrics[k] for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
                         update_seconds=record["update_seconds"], fit_seconds=record["fit_seconds"]))
    write_csv(results / "metricas_por_execucao.csv", rows)
    fields = ["best_validation_loss", "test_loss", "accuracy", "precision_macro", "recall_macro",
              "f1_macro", "update_seconds", "fit_seconds"]
    summaries = []
    for name in MODEL_NAMES:
        relevant = [r for r in rows if r["model"] == name]
        entry = dict(model=name, n_runs=3, parameter_count=relevant[0]["parameter_count"])
        for field in fields:
            values = [r[field] for r in relevant]
            entry[field+"_mean"] = float(np.mean(values))
            entry[field+"_sd"] = float(np.std(values, ddof=1))
        summaries.append(entry)
    write_json(results / "resumo.json", dict(selected_mlp=selection["selected_mlp"], models=summaries,
               settings=SETTINGS, environment=dict(python=platform.python_version(), torch=str(torch.__version__),
               torchvision=str(torchvision.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
               platform=platform.platform(), processor="AMD Ryzen 7 5800X", threads=4, device="CPU")))
    write_csv(results / "resumo.csv", summaries)
    audit = read_json(audit_path)
    audit.update(last_successful_evaluation_at=now(), evaluated_runs=len(rows),
                 verified_prediction_files=True, verified_metrics=True)
    write_json(audit_path, audit)
    print("TESTE: 12 execuções avaliadas; métricas e contagens verificadas.", flush=True)


def figures(root, data_dir):
    seed_all(42)
    results = root / "resultados"
    folder = results / "figuras"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    training_data = MNIST(data_dir, train=True, download=False)
    test_data = MNIST(data_dir, train=False, download=False)
    train_idx = np.load(results / "indices.npz")["train"]
    sample_indices = [int(next(i for i in train_idx if training_data.targets[i].item() == digit))
                      for digit in range(10)]
    fig, axes = plt.subplots(1, 10, figsize=(11, 1.6))
    for digit, (ax, idx) in enumerate(zip(axes, sample_indices)):
        ax.imshow(training_data.data[idx], cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(str(digit)); ax.axis("off")
    fig.tight_layout(); fig.savefig(folder / "exemplos_mnist.png", dpi=220); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for name, ax in zip(MODEL_NAMES, axes.flat):
        history = read_json(results / "execucoes" / f"{name}_17/treino.json")["history"]
        ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Treino", color="#2563a6")
        ax.plot([r["epoch"] for r in history], [r["validation_loss"] for r in history], label="Validação", color="#b45309")
        ax.set(title=LABELS[name], xlabel="Época", ylabel="Entropia cruzada", xticks=range(1, 11))
        ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(folder / "curvas_perda.png", dpi=220); plt.close(fig)
    selected = read_json(results / "selecao_congelada.json")["selected_mlp"]
    confusion_records = {}
    for normalized in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for name, ax in zip([selected, "cnn"], axes):
            cm = np.array(read_json(results / "execucoes" / f"{name}_17/teste.json")["confusion_matrix"])
            values = cm/cm.sum(1, keepdims=True) if normalized else cm
            ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else max(cm.max(), 1))
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, f"{values[i,j]*100:.1f}" if normalized else str(cm[i,j]),
                            ha="center", va="center", fontsize=6.8,
                            color="white" if values[i,j] > values.max()*.55 else "#152536")
            ax.set(title=LABELS[name], xlabel="Dígito previsto", ylabel="Dígito verdadeiro",
                   xticks=range(10), yticks=range(10))
            pairs = sorted([(int(cm[i,j]), i, j, float(cm[i,j]/cm[i].sum()))
                            for i in range(10) for j in range(10) if i != j],
                           key=lambda r: (-r[0], r[1], r[2]))[:5]
            confusion_records[name] = [dict(count=c, true=i, predicted=j, class_error_rate=rate)
                                       for c, i, j, rate in pairs]
        fig.tight_layout(); fig.savefig(folder / ("matrizes_percentuais.png" if normalized else "matrizes_contagens.png"), dpi=240)
        plt.close(fig)
    a = np.load(results / "execucoes" / f"{selected}_17/predicoes_teste.npz")
    b = np.load(results / "execucoes/cnn_17/predicoes_teste.npz")
    y, pa, pb = a["labels"], a["predictions"], b["predictions"]
    categories = [("MLP erra; CNN acerta", (pa != y) & (pb == y)),
                  ("Ambas erram", (pa != y) & (pb != y)),
                  ("MLP acerta; CNN erra", (pa == y) & (pb != y))]
    fig, axes = plt.subplots(3, 4, figsize=(8, 6.8))
    examples = []
    for row, (label, mask) in enumerate(categories):
        ids = np.flatnonzero(mask)[:4]
        for col, ax in enumerate(axes[row]):
            ax.axis("off")
            if col < len(ids):
                idx = int(ids[col])
                ax.imshow(test_data.data[idx], cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
                ax.set_title(f"real {y[idx]} | MLP {pa[idx]} | CNN {pb[idx]}", fontsize=8)
                examples.append(dict(category=label, index=idx, true=int(y[idx]),
                                     mlp=int(pa[idx]), cnn=int(pb[idx])))
        axes[row, 0].text(-.3, .5, label, transform=axes[row, 0].transAxes,
                         va="center", ha="right", rotation=90, fontsize=9)
    fig.tight_layout(); fig.savefig(folder / "erros_comparados.png", dpi=220); plt.close(fig)
    disagreements = dict(mlp_wrong_cnn_right=int(((pa != y)&(pb == y)).sum()),
                         both_wrong=int(((pa != y)&(pb != y)).sum()),
                         mlp_right_cnn_wrong=int(((pa == y)&(pb != y)).sum()),
                         both_right=int(((pa == y)&(pb == y)).sum()))
    assert sum(disagreements.values()) == 10000
    payload = dict(sample_indices=sample_indices, examples=examples,
                   top_confusions=confusion_records, paired_errors=disagreements,
                   representative_seed=17)
    write_json(results / "analise_erros.json", payload)
    # Dados visuais reais, também disponíveis para montar um LaTeX autocontido.
    np.savez_compressed(results / "imagens_relatorio.npz",
                        samples=training_data.data[sample_indices].numpy(),
                        errors=test_data.data[[e["index"] for e in examples]].numpy())
    print("FIGURAS: exemplos, perdas, matrizes e erros gerados a partir dos arquivos verificados.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "check", "train", "evaluate", "figures", "all"])
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "dados_mnist")
    args = parser.parse_args()
    seed_all(42)
    stages = ["prepare", "check", "train", "evaluate", "figures"] if args.stage == "all" else [args.stage]
    for stage in stages:
        {"prepare": prepare, "check": smoke_check, "train": train,
         "evaluate": evaluate, "figures": figures}[stage](ROOT, args.data_dir)


if __name__ == "__main__":
    main()

"""Confere os resultados publicados sem dados brutos, pesos ou treinamento."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from projeto import (ROOT, MODEL_NAMES, SETTINGS, calculate_metrics, digest,
                     make_model, parameter_count, protocol_fingerprint, read_json)


def verify_manifest(root=ROOT):
    root = Path(root)
    manifest = read_json(root / "manifesto_publicacao.json")
    for filename, checksum in manifest["files_sha256"].items():
        path = root / filename
        assert path.is_file(), f"Arquivo ausente: {filename}"
        assert digest(path.read_bytes()) == checksum, f"SHA-256 divergente: {filename}"
    listed = {name for name in manifest["files_sha256"] if name.startswith("resultados_publicados/")}
    actual = {p.relative_to(root).as_posix() for p in (root / "resultados_publicados").rglob("*") if p.is_file()}
    assert listed == actual, "A seleção de arquivos publicados difere do manifesto"
    return manifest


def verify_published(root=ROOT):
    root = Path(root)
    manifest = verify_manifest(root)
    results = root / "resultados_publicados"
    data = read_json(results / "dados.json")
    assert data["settings"] == SETTINGS
    assert data["normalization"]["estimated_on"] == "train_50000"
    assert data["normalization"]["ddof"] == 0
    with np.load(results / "indices.npz", allow_pickle=False) as indices:
        train, val = indices["train"], indices["validation"]
        assert train.shape == (50000,) and val.shape == (10000,)
        assert not np.intersect1d(train, val).size
        np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(60000))
        assert digest(train.tobytes()) == data["train_indices_sha256"]
        assert digest(val.tobytes()) == data["validation_indices_sha256"]
    counts = data["counts"]
    for name, size in [("original_train", 60000), ("train", 50000), ("validation", 10000), ("test", 10000)]:
        assert len(counts[name]) == 10 and sum(counts[name]) == size
    np.testing.assert_array_equal(np.array(counts["train"]) + counts["validation"], counts["original_train"])
    with (results / "classes.csv").open(encoding="utf-8") as stream:
        classes = list(csv.DictReader(stream))
    assert len(classes) == 10
    for digit, row in enumerate(classes):
        assert int(row["digit"]) == digit
        assert all(int(row[key]) == counts[key][digit] for key in counts)

    selection_path = results / "selecao_congelada.json"
    selection = read_json(selection_path)
    fingerprint = protocol_fingerprint(data)
    assert not selection["test_used_for_selection"]
    assert selection["protocol_sha256"] == fingerprint
    audit = read_json(results / "auditoria_teste.json")
    assert audit["selection_sha256"] == digest(selection_path.read_bytes())
    assert datetime.fromisoformat(selection["frozen_at"]) < datetime.fromisoformat(audit["first_test_evaluation_started_at"])
    assert audit["evaluated_runs"] == 12 and audit["verified_metrics"]
    initial = read_json(results / "checagem_inicial.json")
    assert initial["passed"] and initial["protocol_sha256"] == fingerprint
    with (results / "metricas_por_execucao.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert {(r["model"], int(r["seed"])) for r in rows} == {(m, s) for m in MODEL_NAMES for s in SETTINGS["seeds"]}
    summary = read_json(results / "resumo.json")
    assert summary["settings"] == SETTINGS
    assert summary["selected_mlp"] == selection["selected_mlp"]
    means, labels_reference, predictions = {}, None, {}
    for name in MODEL_NAMES:
        nparams = parameter_count(make_model(name))
        val_losses = []
        for seed in SETTINGS["seeds"]:
            folder = results / "execucoes" / f"{name}_{seed}"
            record = read_json(folder / "treino.json")
            test = read_json(folder / "teste.json")
            assert record["model"] == test["model"] == name
            assert record["seed"] == test["seed"] == seed
            assert record["settings"] == SETTINGS
            assert record["source_sha256"] == digest((root / "projeto.py").read_bytes())
            assert record["protocol_sha256"] == fingerprint
            assert record["parameter_count"] == nparams
            assert digest((folder / "treino.json").read_bytes()) == selection["run_records_sha256"][f"{name}_{seed}"]
            assert test["selection_sha256"] == digest(selection_path.read_bytes())
            history = record["history"]
            assert len(history) == SETTINGS["epochs"]
            assert [r["epoch"] for r in history] == list(range(1, SETTINGS["epochs"] + 1))
            best = min(history, key=lambda r: r["validation_loss"])
            assert best["epoch"] == record["best_epoch"]
            assert best["validation_loss"] == record["best_validation_loss"]
            assert record["checkpoint_restoration_verified"]  # Registro histórico; não há pesos publicados.
            val_losses.append(record["best_validation_loss"])
            with (folder / "historico.csv").open(encoding="utf-8") as stream:
                saved_history = list(csv.DictReader(stream))
            assert len(saved_history) == len(history)
            for a, b in zip(saved_history, history):
                assert all(float(a[key]) == value for key, value in b.items())
            with np.load(folder / "predicoes_teste.npz", allow_pickle=False) as pred:
                labels, predicted, logits = pred["labels"], pred["predictions"], pred["logits"]
                assert labels.shape == predicted.shape == (10000,) and logits.shape == (10000, 10)
                assert np.isfinite(logits).all()
                np.testing.assert_array_equal(pred["indices"], np.arange(10000))
                np.testing.assert_array_equal(logits.argmax(1), predicted)
                if labels_reference is None:
                    labels_reference = labels.copy()
                np.testing.assert_array_equal(labels, labels_reference)
                np.testing.assert_array_equal(np.bincount(labels, minlength=10), counts["test"])
                assert digest(labels.tobytes()) == data["test_labels_sha256"]
                assert digest(predicted.tobytes()) == test["predictions_sha256"]
                metrics = calculate_metrics(labels, predicted)
                predictions[name, seed] = predicted.copy()
            np.testing.assert_array_equal(metrics["confusion_matrix"], test["confusion_matrix"])
            assert metrics["per_class"] == test["per_class"]
            assert np.array(test["confusion_matrix"]).sum() == 10000
            row = next(r for r in rows if r["model"] == name and int(r["seed"]) == seed)
            for field in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
                assert metrics[field] == test[field] == float(row[field])
            for field in ["parameter_count", "best_epoch", "best_validation_loss", "update_seconds", "fit_seconds"]:
                assert float(row[field]) == record[field]
            assert float(row["test_loss"]) == test["loss"]
        means[name] = float(np.mean(val_losses))
        aggregated = next(m for m in summary["models"] if m["model"] == name)
        assert aggregated["parameter_count"] == nparams and aggregated["n_runs"] == 3
        for field in ["best_validation_loss", "test_loss", "accuracy", "precision_macro", "recall_macro", "f1_macro", "update_seconds", "fit_seconds"]:
            values = [float(r[field]) for r in rows if r["model"] == name]
            np.testing.assert_allclose(aggregated[field + "_mean"], np.mean(values), rtol=0, atol=1e-12)
            np.testing.assert_allclose(aggregated[field + "_sd"], np.std(values, ddof=1), rtol=0, atol=1e-12)
    winner = min(MODEL_NAMES[:-1], key=lambda name: (means[name], parameter_count(make_model(name))))
    assert winner == selection["selected_mlp"]
    with (results / "resumo.csv").open(encoding="utf-8") as stream:
        aggregated_rows = list(csv.DictReader(stream))
    assert len(aggregated_rows) == len(MODEL_NAMES)
    for item in summary["models"]:
        row = next(r for r in aggregated_rows if r["model"] == item["model"])
        assert all(float(row[k]) == value for k, value in item.items() if k != "model")
    errors = read_json(results / "analise_erros.json")
    seed = SETTINGS["representative_seed"]
    a, b, y = predictions[winner, seed], predictions["cnn", seed], labels_reference
    masks = {
        "mlp_wrong_cnn_right": (a != y) & (b == y),
        "mlp_right_cnn_wrong": (a == y) & (b != y),
        "both_wrong": (a != y) & (b != y),
        "both_right": (a == y) & (b == y),
    }
    assert errors["paired_errors"] == {k: int(v.sum()) for k, v in masks.items()}
    return dict(verified_runs=12, verified_predictions=120000,
                verified_reference_files=len(manifest["files_sha256"]),
                verified_split=True, verified_metrics=True, verified_aggregates=True,
                verified_selection_before_test=True, reference_weights_required=False)


if __name__ == "__main__":
    result = verify_published()
    print(f"PUBLICADOS CONFERIDOS: {result['verified_runs']} execuções, "
          f"{result['verified_predictions']} previsões, divisão, métricas e seleção. Nenhum treinamento realizado.")

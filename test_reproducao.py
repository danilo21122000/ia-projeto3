"""Regressões do fluxo de reprodução em clone sem checkpoints."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projeto import MODEL_NAMES, SETTINGS
from reproduzir import compare_results, prepare_workspace


class ReproductionTests(unittest.TestCase):
    def test_workspace_does_not_copy_records_or_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "projeto"
            root.mkdir()
            (root / "projeto.py").write_text("# motor científico preservado\n", encoding="utf-8")
            run = root / "resultados/execucoes/mlp_a_17"
            run.mkdir(parents=True)
            (run / "treino.json").write_text("{}")
            workspace = prepare_workspace(root, Path(directory) / "nova_execucao")
            self.assertEqual([p.name for p in workspace.iterdir()], ["projeto.py"])
            self.assertEqual((root / "projeto.py").read_bytes(), (workspace / "projeto.py").read_bytes())
            self.assertTrue((run / "treino.json").is_file())
            self.assertFalse((workspace / "resultados").exists())

    def test_nonempty_output_is_rejected_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "nao_alterar.txt"
            sentinel.write_text("preservar")
            with self.assertRaisesRegex(ValueError, "vazia"):
                prepare_workspace(root, root)
            self.assertEqual(sentinel.read_text(), "preservar")

    def test_new_default_workspaces_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "projeto.py").write_text("# experimento\n")
            first, second = prepare_workspace(root), prepare_workspace(root)
            self.assertNotEqual(first, second)
            self.assertTrue((first / "projeto.py").exists())

    def test_comparison_detects_changed_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            reference, reproduced = Path(directory) / "ref", Path(directory) / "novo"
            labels = np.arange(10)
            for folder in [reference, reproduced]:
                for name in MODEL_NAMES:
                    for seed in SETTINGS["seeds"]:
                        run = folder / "execucoes" / f"{name}_{seed}"
                        run.mkdir(parents=True)
                        record = dict(source_sha256="same_code", protocol_sha256="same_protocol",
                            checkpoint_restoration_verified=True, history=[{}]*10,
                            update_seconds=1.0, fit_seconds=2.0)
                        (run / "treino.json").write_text(json.dumps(record))
                        (run / "teste.json").write_text(json.dumps(dict(accuracy=1.0, precision_macro=1.0,
                            recall_macro=1.0, f1_macro=1.0)))
                        if folder == reproduced:
                            (run / "melhor.pt").write_bytes(b"fixture")
                        np.savez(run / "predicoes_teste.npz", labels=labels,
                                 predictions=labels, logits=np.eye(10))
                (folder / "selecao_congelada.json").write_text(json.dumps(dict(selected_mlp="mlp_b")))
            result = compare_results(reference, reproduced)
            self.assertTrue(result["all_predictions_identical"])
            changed = reproduced / "execucoes/mlp_a_17/predicoes_teste.npz"
            logits = np.eye(10)
            logits[0] = np.eye(10)[1]
            np.savez(changed, labels=labels, predictions=logits.argmax(1), logits=logits)
            result = compare_results(reference, reproduced)
            self.assertFalse(result["all_predictions_identical"])
            self.assertEqual(result["runs"][0]["different_predictions"], 1)


if __name__ == "__main__":
    unittest.main()

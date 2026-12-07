"""Regressões da separação de arquivos e da conferência antes de treinar."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projeto import digest
from reproduzir import check_preparation, ensure_outside_published, prepare_workspace
from verificar_publicados import verify_manifest


class PublicationTests(unittest.TestCase):
    def test_output_inside_published_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "projeto.py").write_text("# fixture\n")
            destination = root / "resultados_publicados/nova"
            with self.assertRaisesRegex(ValueError, "resultados_publicados"):
                prepare_workspace(root, destination)
            self.assertFalse(destination.exists())

    def test_raw_data_inside_published_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "resultados_publicados"):
                ensure_outside_published(root, root / "resultados_publicados/dados")
            ensure_outside_published(root, root / "dados_mnist")

    def make_reference(self, root):
        published = root / "resultados_publicados"
        published.mkdir()
        (root / "projeto.py").write_text("# fixture de teste\n")
        (published / "dados.json").write_text('{}\n')
        files = [root / "projeto.py", published / "dados.json"]
        (root / "manifesto_publicacao.json").write_text(json.dumps({
            "files_sha256": {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in files}}))
        return published

    def test_modified_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            published = self.make_reference(root)
            verify_manifest(root)
            (published / "dados.json").write_text('{"mudou": true}')
            with self.assertRaisesRegex(AssertionError, "SHA-256"):
                verify_manifest(root)

    def test_unlisted_published_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            published = self.make_reference(root)
            (published / "nao_publicar.txt").write_text('fixture')
            with self.assertRaisesRegex(AssertionError, "seleção"):
                verify_manifest(root)

    def test_preparation_accepts_identical_and_rejects_changed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "ref", Path(directory) / "new"
            for folder in [a, b]:
                folder.mkdir()
                (folder / "dados.json").write_text('{"mean": 0.13}')
                np.savez(folder / "indices.npz", train=[0, 2], validation=[1, 3])
            check_preparation(a, b)
            (b / "dados.json").write_text('{"mean": 0.14}')
            with self.assertRaisesRegex(ValueError, "não iniciar"):
                check_preparation(a, b)

    def test_changed_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "ref", Path(directory) / "new"
            for folder in [a, b]:
                folder.mkdir()
                (folder / "dados.json").write_text('{}')
            np.savez(a / "indices.npz", train=[0, 2], validation=[1, 3])
            np.savez(b / "indices.npz", train=[1, 2], validation=[0, 3])
            with self.assertRaises(AssertionError):
                check_preparation(a, b)


if __name__ == "__main__":
    unittest.main()

"""Reproduz o experimento em uma pasta vazia, sem depender de pesos locais.

O código experimental é copiado sem alterações. Resultados novos e referências
ficam separados, inclusive os tempos de treinamento e os registros de seleção.
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from projeto import ROOT, MODEL_NAMES, SETTINGS, digest, now, read_json, write_json
from verificar_publicados import verify_published


def ensure_outside_published(project_root, path):
    reference = (Path(project_root) / "resultados_publicados").resolve()
    if Path(path).expanduser().resolve().is_relative_to(reference):
        raise ValueError("Saídas e dados brutos não podem ser gravados em resultados_publicados/.")


def execution_environment():
    processor = platform.processor() or None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break
    return dict(python=platform.python_version(), platform=platform.platform(),
                processor=processor, configured_threads=SETTINGS["threads"],
                peak_memory_measured=False)


def check_preparation(reference_dir, reproduced_dir):
    """Confere dados, normalização e índices antes de iniciar os treinamentos."""
    reference_dir, reproduced_dir = Path(reference_dir), Path(reproduced_dir)
    if read_json(reference_dir / "dados.json") != read_json(reproduced_dir / "dados.json"):
        raise ValueError("Os dados ou a normalização diferem da referência; não iniciar os treinamentos.")
    with np.load(reference_dir / "indices.npz") as old, np.load(reproduced_dir / "indices.npz") as new:
        for name in ["train", "validation"]:
            np.testing.assert_array_equal(old[name], new[name])


def prepare_workspace(project_root, output_dir=None):
    """Copia somente o motor experimental; nunca importa registros ou pesos."""
    project_root = Path(project_root).resolve()
    if output_dir is None:
        parent = project_root / ".reproducoes"
        parent.mkdir(exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="execucao-", dir=parent))
    else:
        workspace = Path(output_dir).expanduser().resolve()
        ensure_outside_published(project_root, workspace)
        if workspace.exists() and (not workspace.is_dir() or any(workspace.iterdir())):
            raise ValueError("A pasta de saída precisa estar vazia. Escolha outra para preservar os arquivos existentes.")
        workspace.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(project_root / "projeto.py", workspace / "projeto.py")
    assert (workspace / "projeto.py").read_bytes() == (project_root / "projeto.py").read_bytes()
    return workspace


def compare_results(reference_dir, reproduced_dir):
    """Compara previsões e métricas; tempos novos não substituem os originais."""
    reference_dir, reproduced_dir = Path(reference_dir), Path(reproduced_dir)
    comparisons = []
    for name in MODEL_NAMES:
        for seed in SETTINGS["seeds"]:
            relative = Path("execucoes") / f"{name}_{seed}"
            reference, reproduced = reference_dir / relative, reproduced_dir / relative
            new_record = read_json(reproduced / "treino.json")
            assert (reproduced / "melhor.pt").is_file()
            assert new_record["checkpoint_restoration_verified"]
            assert len(new_record["history"]) == SETTINGS["epochs"]
            old_record = read_json(reference / "treino.json")
            assert new_record["source_sha256"] == old_record["source_sha256"]
            assert new_record["protocol_sha256"] == old_record["protocol_sha256"]
            with np.load(reference / "predicoes_teste.npz") as old, np.load(reproduced / "predicoes_teste.npz") as new:
                np.testing.assert_array_equal(old["labels"], new["labels"])
                assert new["logits"].shape == old["logits"].shape
                np.testing.assert_array_equal(new["predictions"], new["logits"].argmax(1))
                differences = int(np.count_nonzero(old["predictions"] != new["predictions"]))
                logits_identical = bool(np.array_equal(old["logits"], new["logits"]))
                max_logit_difference = float(np.max(np.abs(old["logits"]-new["logits"])))
                image_count = len(new["labels"])
            old_metrics, new_metrics = read_json(reference / "teste.json"), read_json(reproduced / "teste.json")
            metric_differences = {field: float(new_metrics[field]-old_metrics[field]) for field in
                                  ["accuracy", "precision_macro", "recall_macro", "f1_macro"]}
            comparisons.append(dict(model=name, seed=seed, images=image_count,
                different_predictions=differences, identical_logits=logits_identical,
                maximum_absolute_logit_difference=max_logit_difference,
                metric_differences=metric_differences,
                update_seconds=new_record["update_seconds"], fit_seconds=new_record["fit_seconds"]))
    old_selection = read_json(reference_dir / "selecao_congelada.json")
    new_selection = read_json(reproduced_dir / "selecao_congelada.json")
    return dict(verified_runs=len(comparisons),
                verified_predictions=sum(r["images"] for r in comparisons),
                all_predictions_identical=all(r["different_predictions"] == 0 for r in comparisons),
                all_logits_identical=all(r["identical_logits"] for r in comparisons),
                all_metrics_identical=all(all(d == 0 for d in r["metric_differences"].values()) for r in comparisons),
                same_selected_mlp=old_selection["selected_mlp"] == new_selection["selected_mlp"],
                original_selected_mlp=old_selection["selected_mlp"],
                reproduced_selected_mlp=new_selection["selected_mlp"], runs=comparisons)


def reference_checksums(folder):
    """Inclui pesos quando existem; funciona em um clone que não os contém."""
    return {str(path.relative_to(folder)): digest(path.read_bytes())
            for path in sorted(folder.rglob("*")) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Pasta vazia; o padrão cria uma nova em .reproducoes/.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dados_mnist",
                        help="Cache MNIST; dados_mnist/ é ignorada pelo Git.")
    parser.add_argument("--check-only", action="store_true",
                        help="Obtém/confere os dados e executa checagens, sem treinar as dez épocas.")
    parser.add_argument("--strict", action="store_true",
                        help="Retorna erro se previsões, logits, métricas ou MLP selecionada diferirem da referência.")
    args = parser.parse_args()
    try:
        ensure_outside_published(ROOT, args.data_dir)
    except ValueError as error:
        parser.error(str(error))
    reference = ROOT / "resultados_publicados"
    if not (reference / "selecao_congelada.json").is_file():
        parser.error("A referência em resultados_publicados/ é necessária para a comparação.")
    for name in MODEL_NAMES:
        for seed in SETTINGS["seeds"]:
            run = reference / "execucoes" / f"{name}_{seed}"
            for filename in ["treino.json", "teste.json", "predicoes_teste.npz"]:
                if not (run / filename).is_file():
                    parser.error(f"Arquivo de referência ausente: {run / filename}")
    verify_published(ROOT)
    before = reference_checksums(reference)
    try:
        workspace = prepare_workspace(ROOT, args.output_dir)
    except ValueError as error:
        parser.error(str(error))
    source_sha = digest((ROOT / "projeto.py").read_bytes())
    write_json(workspace / "ambiente_execucao.json", execution_environment())
    print(f"REPRODUÇÃO DO ZERO: {workspace}", flush=True)
    print("Somente o código foi copiado; nenhum peso ou registro anterior foi reutilizado.", flush=True)
    started = now()
    def run_stage(stage):
        command = [sys.executable, str(workspace / "projeto.py"), stage,
                   "--data-dir", str(args.data_dir.expanduser().resolve())]
        subprocess.run(command, cwd=workspace, check=True)

    try:
        run_stage("prepare")
        check_preparation(reference, workspace / "resultados")
        run_stage("check")
        if args.check_only:
            write_json(workspace / "preparo_verificado.json", dict(
                preparation_checked=True, full_experiment_completed=False,
                stages=["prepare", "check"], source_sha256=source_sha,
                reference_data_and_indices_identical=True))
            print("PREPARO APROVADO: dados, divisão e checagens conferidos. O experimento completo não foi executado.", flush=True)
            return
        for stage in ["train", "evaluate", "figures"]:
            run_stage(stage)
        comparison = compare_results(reference, workspace / "resultados")
    finally:
        if reference_checksums(reference) != before:
            raise RuntimeError("Os arquivos de referência foram alterados durante a reprodução.")
        if digest((ROOT / "projeto.py").read_bytes()) != source_sha:
            raise RuntimeError("O código experimental mudou durante a reprodução.")
    comparison.update(started_at=started, finished_at=now(),
                      source_sha256=source_sha, reproduction_script_sha256=digest(Path(__file__).read_bytes()),
                      python_executable=sys.executable, platform=platform.platform(),
                      no_reference_weights_used=True, reference_files_unchanged=True,
                      reference_files_sha256=before, workspace=str(workspace))
    output = workspace / "comparacao_reproducao.json"
    write_json(output, comparison)
    print(f"COMPARAÇÃO: {comparison['verified_runs']} treinos e {comparison['verified_predictions']} previsões.", flush=True)
    print(f"Previsões idênticas: {comparison['all_predictions_identical']}; "
          f"logits idênticos: {comparison['all_logits_identical']}; "
          f"mesma MLP: {comparison['same_selected_mlp']}.", flush=True)
    print(f"Registro: {output}", flush=True)
    if args.strict and not all(comparison[field] for field in ["all_predictions_identical",
                             "all_logits_identical", "all_metrics_identical", "same_selected_mlp"]):
        raise SystemExit("A reprodução terminou, mas diferiu da referência. Consulte o registro antes de concluir.")


if __name__ == "__main__":
    main()

# Resultados publicados

Esta pasta preserva cópias exatas de 63 arquivos selecionados da execução
original do experimento MNIST. Eles são referências para consulta e
comparação. Os scripts de reprodução gravam novas saídas em `.reproducoes/`,
sem sobrescrever esta pasta.

| Arquivos | Conteúdo |
|---|---|
| `dados.json` | Protocolo, normalização, quantidades por classe e SHA-256 dos arrays de dados e índices. |
| `indices.npz` | Índices originais dos 50.000 exemplos de treino e dos 10.000 de validação. |
| `classes.csv` | Quantidades de cada dígito nos conjuntos. |
| `checagem_inicial.json` | Registro histórico das verificações anteriores ao treinamento. |
| `selecao_congelada.json` | Critério, candidatos e decisão sobre a MLP, registrada antes do teste. |
| `auditoria_teste.json` | Horários da avaliação, assinatura da seleção e verificações registradas. |
| `metricas_por_execucao.csv` | Métricas, melhores épocas, parâmetros e tempos das 12 execuções. |
| `resumo.csv`, `resumo.json` | Média e desvio padrão amostral por arquitetura, protocolo e ambiente. |
| `analise_erros.json` | Contagens das confusões, índices dos exemplos e comparação dos erros. |
| `execucoes/<modelo>_<semente>/treino.json` | Histórico, métricas de validação, época escolhida e assinaturas do código, protocolo e pesos originais. |
| `execucoes/<modelo>_<semente>/historico.csv` | Perdas e acurácias ao final das dez épocas. |
| `execucoes/<modelo>_<semente>/teste.json` | Métricas por classe, matriz de confusão, perda e assinatura das previsões. |
| `execucoes/<modelo>_<semente>/predicoes_teste.npz` | Índices, rótulos, previsões e logits das 10.000 imagens de teste. |
| `figuras/*.png` | Exemplos, curvas de perda, matrizes em contagens e porcentagens e erros comparados. |

São 12 pastas de execução: quatro arquiteturas × três sementes. Os arquivos
NPZ contêm arrays numéricos e são carregados sem `pickle`. As previsões e os
logits são saídas dos modelos, não pesos nem imagens brutas do MNIST.

Os pesos `melhor.pt` ficam fora do Git. Por isso, esta pasta não deve ser usada
como uma execução para retomar o treinamento ou restaurar modelos. O comando
`python reproduzir.py` cria os pesos e registros em uma pasta nova e compara
os resultados ao terminar.

As assinaturas dos pesos nos JSONs documentam os arquivos originais ausentes;
não significam que esses pesos estejam distribuídos. Use
`python verificar_publicados.py` para conferir o que pode ser validado sem
eles. As assinaturas dos arquivos selecionados estão no
`manifesto_publicacao.json` da raiz. Relatório, LaTeX, dados brutos e arquivos
exclusivos da diagramação foram excluídos desta seleção.

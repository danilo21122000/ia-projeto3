# Reconhecimento de dígitos MNIST: Projeto 3

Mini-projeto III da disciplina de Inteligência Artificial. Compara três redes
totalmente conectadas (MLPs) e uma rede convolucional pequena, no estilo LeNet,
para reconhecer dígitos manuscritos. A comparação considera perda, acurácia,
precisão, revocação, F1 macro, matrizes de confusão, parâmetros e tempos.

Autoria: Danilo, [danilo21122000](https://github.com/danilo21122000).

Este experimento usa MNIST e é independente dos dados e das divisões dos
[Projetos 1](https://github.com/danilo21122000/ia-projeto1) e
[2](https://github.com/danilo21122000/ia-projeto2), feitos com outras bases.
Nenhum arquivo desses repositórios é necessário para executá-lo.

## Conteúdo

```text
projeto.py                 núcleo científico original, preservado byte a byte
reproduzir.py              execução isolada, conferência dos dados e comparação
verificar_publicados.py    auditoria sem pesos, dados brutos ou treinamento
test_projeto.py            testes das métricas, modelos e salvamento de pesos
test_reproducao.py         testes da reprodução e preservação dos arquivos
test_publicacao.py         testes da integridade e da conferência do preparo
requirements.txt           versões das dependências científicas e transitivas
.python-version            versão de referência do Python
.gitignore                 dados, pesos, saídas novas, caches e arquivos locais
.gitattributes             preservação dos bytes usados nas assinaturas SHA-256
manifesto_publicacao.json  seleção de arquivos, procedência e assinaturas
resultados_publicados/     cópias exatas dos resultados selecionados
```

O relatório, seu LaTeX e os scripts exclusivos de diagramação não fazem parte
desta distribuição. As figuras científicas estão incluídas como resultados.
Os pesos são arquivos `.pt` do PyTorch, e não `.joblib`; ambos os formatos
ficam ignorados pelo Git. Os pesos originais não são necessários para repetir
o experimento: são gerados novamente a partir do código.

## Ambiente e instalação

Referência: **Python 3.12.3, Linux, CPU**. Bibliotecas principais: PyTorch
`2.15.0+cpu`, torchvision `0.29.2+cpu`, NumPy `2.5.4`, scikit-learn `1.9.1`
e Matplotlib `3.11.2`. As versões transitivas estão em `requirements.txt`.
Não são necessárias as dependências usadas para diagramar o relatório.

Execute os comandos na raiz deste repositório, na ordem indicada. Se houver
erro, confira a mensagem antes de passar ao próximo comando.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Para reproduzir o ambiente de referência, `python3 --version` deve mostrar
`Python 3.12.3`. A instalação exige acesso aos índices de pacotes e a
disponibilidade das versões registradas. Na preparação desta publicação,
foi usado o ambiente já existente; não foi feita uma instalação limpa.

## Conferir testes e resultados publicados

Com o ambiente ativado:

```bash
python -m unittest -v
python verificar_publicados.py
```

Os testes usam dados pequenos e temporários; não repetem os 12 treinamentos.
O segundo comando confere os SHA-256, os índices, os históricos, as 120.000
previsões, as matrizes, as métricas, suas agregações e o registro da escolha
da MLP antes do teste. Não exige os pesos nem consulta o MNIST bruto.
As verificações de restauração de pesos presentes nos registros originais
são evidências históricas; esse comando não restaura pesos ausentes.

## Obter e conferir os dados

É usado o [MNIST do torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html),
com 60.000 imagens de treinamento e 10.000 de teste, de 28 × 28 pixels.
Para baixar, preparar e conferir os dados sem executar os treinamentos completos:

```bash
python reproduzir.py --check-only
```

O torchvision obtém os arquivos do MNIST e verifica os downloads. O código
confere as dimensões, os rótulos e os SHA-256 das imagens e dos rótulos em
relação a `resultados_publicados/dados.json`. Também compara os índices
recriados com `resultados_publicados/indices.npz` e confere a normalização.
Uma diferença interrompe o fluxo antes dos treinamentos completos.

Esse comando também executa a checagem real: um passo de atualização por
arquitetura, com conferência das saídas, gradientes, alteração dos pesos e
salvamento/restauração em memória. Não executa as dez épocas por modelo.
O arquivo `preparo_verificado.json` informa explicitamente que o experimento
completo não foi executado; não são criados registros falsos de treinamento.

Os dados baixados ficam em `dados_mnist/`, ignorada pelo Git. Para usar um
cache existente, acrescente `--data-dir /caminho/para/dados_mnist` ao comando.
Os hashes publicados correspondem aos arrays de imagens e rótulos carregados,
não aos arquivos compactados do download.

## Gerar modelos e resultados

Depois das conferências anteriores:

```bash
python reproduzir.py
```

Cada chamada cria uma pasta nova em `.reproducoes/execucao-.../`, ignorada
pelo Git. Somente `projeto.py` é copiado para ela; nenhum histórico, previsão
ou peso publicado é usado como execução já concluída. O fluxo é:

1. `prepare`: obter os dados, refazer a divisão e calcular a normalização;
2. conferir os dados, os índices e a normalização com a referência publicada;
3. `check`: executar as verificações iniciais com o código real;
4. `train`: treinar as quatro arquiteturas nas três sementes e registrar a MLP escolhida;
5. `evaluate`: restaurar os melhores pesos e avaliar no teste;
6. `figures`: gerar curvas, matrizes e exemplos de erros;
7. comparar as novas previsões, logits, métricas e MLP escolhida com a referência.

A nova pasta contém `resultados/execucoes/<modelo>_<semente>/melhor.pt`,
históricos, métricas, previsões, figuras e `comparacao_reproducao.json`.
`ambiente_execucao.json` registra o ambiente e o processador da máquina da
nova execução. Os tempos novos ficam nessa pasta. Os resultados publicados permanecem
intactos. O caminho da execução é mostrado no terminal.

Para exigir igualdade exata na comparação:

```bash
python reproduzir.py --strict
```

Sem `--strict`, eventuais diferenças numéricas são registradas e mostradas.
Com `--strict`, diferenças nas previsões, logits, métricas ou MLP escolhida
fazem o comando terminar com erro. Os dados, a divisão, a normalização e o
código precisam coincidir em ambos os modos. Resultados idênticos não são
garantidos entre versões, processadores ou plataformas diferentes.

`--output-dir PASTA_VAZIA` permite escolher o destino. Pastas não vazias são
recusadas. Uma execução interrompida é preservada; a chamada seguinte cria
uma nova execução desde o início. O comando não retoma um treino parcial.
`--check-only` e o fluxo completo também usam pastas diferentes.

As etapas individuais do núcleo existem em `projeto.py`, mas a entrada
recomendada nesta distribuição é `reproduzir.py`. Executar o núcleo
diretamente na raiz grava em `resultados/`, igualmente ignorada pelo Git;
não utiliza `resultados_publicados/` como execução para retomar.

## Protocolo preservado

- Divisão estratificada com semente 42: 50.000 imagens de treino, 10.000 de
  validação e as 10.000 oficiais de teste. Mesmos índices para todos os modelos.
- Pixels divididos por 255 e normalizados pela média e pelo desvio padrão
  populacional calculados exclusivamente nos pixels das 50.000 imagens de treino.
- MLP A: `784 → 128 → 10`; MLP B: `784 → 256 → 10`;
  MLP C: `784 → 128 → 64 → 10`, com ReLU nas camadas ocultas.
- CNN: `conv(1,6,5,padding=2) → ReLU → max-pool(2) → conv(6,16,5) → ReLU →
  max-pool(2) → flatten → linear(400,120) → ReLU → linear(120,84) → ReLU → linear(84,10)`.
- SGD com taxa `0,01`, momentum `0,9`, lote `64` e dez épocas. CPU com quatro
  threads, algoritmos determinísticos e sementes `17`, `29` e `43`: 12 treinamentos.
- CrossEntropyLoss sobre logits. Softmax não é aplicada antes dessa perda.
- Melhor época pela menor perda de validação de cada execução. MLP escolhida
  pela menor média dessas perdas nas três sementes; empate exato favorece
  menos parâmetros. Escolha registrada antes da inferência no teste.
- Curvas calculadas em modo de avaliação ao final das épocas. Figuras com
  semente 17, definida antecipadamente. Métricas macro com mesmo peso por classe;
  média e desvio padrão amostral (`ddof=1`) entre as três sementes.
- Matriz de confusão com linhas verdadeiras e colunas previstas, na ordem 0–9.
  As três repetições não constituem um teste de significância estatística.

O núcleo `projeto.py` mantém os bytes e a assinatura usados nos registros
originais. Foram adaptados apenas a organização da distribuição, a entrada
de reprodução e as conferências auxiliares.

## Recursos e tempos observados

Máquina original: Ryzen 7 5800X, 64 GB de RAM, Linux, CPU com quatro threads.
Não foi usada GPU. A memória máxima consumida pelo processo não foi medida;
64 GB é a capacidade da máquina, não uma exigência medida do programa.

| Modelo | Parâmetros | Tempo médio do laço de dez épocas |
|---|---:|---:|
| MLP A | 101.770 | 5,19 s |
| MLP B | 203.530 | 6,24 s |
| MLP C | 109.386 | 5,72 s |
| CNN | 61.706 | 26,39 s |

As médias vêm de `resultados_publicados/resumo.json`. A soma dos laços dos
12 treinamentos foi aproximadamente 130,6 s, sem contar download, preparação,
inicializações, avaliação final e geração das figuras. `fit_seconds` inclui
o laço das épocas, avaliações de treino/validação e gravação dos melhores
pesos. `update_seconds` mede forward, perda, backward e passo do SGD,
excluindo obtenção dos lotes, avaliações e gravações. O tempo completo e o
consumo de recursos dependem do computador, das versões e da carga da máquina.

O campo `environment.processor` produzido pelo núcleo original em
`resumo.json` contém um nome fixo da máquina original. O núcleo foi preservado
para manter a procedência do experimento; em outras máquinas, consulte o
novo `ambiente_execucao.json` para identificar o processador efetivamente usado.

## Verificações da preparação para publicação

Em 7 de dezembro de 2026, no ambiente original:

- os 13 testes automatizados passaram;
- as 120.000 previsões publicadas foram usadas para recalcular as métricas,
  conferir as matrizes, as agregações e a seleção anterior ao teste;
- `--check-only` foi executado com os dados reais do cache original: divisão
  e normalização coincidiram, e passaram as checagens das quatro arquiteturas;
- os 63 resultados selecionados e o núcleo científico foram conferidos
  byte a byte; os arquivos originais foram preservados por SHA-256;
- as dependências instaladas passaram em `pip check`.

Não foram repetidos os 12 treinamentos completos para organizar a publicação.
Não foram testados uma instalação limpa, um novo download dos dados ou o
envio ao GitHub. Os comandos Git ficam a cargo do autor.

## Créditos e referências

O experimento foi implementado diretamente em PyTorch. Os dados e as
bibliotecas mantêm seus autores e referências:

- LeCun, Cortes e Burges: [MNIST](https://yann.lecun.com/exdb/mnist/);
  carregamento pelo [torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).
- Zhang, Lipton, Li e Smola. *Dive into Deep Learning*, Cambridge University
  Press, 2023: [MLP, convoluções, pooling e LeNet](https://classic.d2l.ai/).
- PyTorch: [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
  e [reprodutibilidade](https://docs.pytorch.org/docs/stable/notes/randomness.html).
- scikit-learn: [precisão, revocação e F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html).
- Matplotlib: [documentação](https://matplotlib.org/stable/).

# Perceptron de Camada Única em C

Implementação *from scratch* de um **Perceptron de camada única** em C puro para classificação binária, com pré-processamento (ETL) e avaliação em Python.

Trabalho da disciplina **Sistemas Inteligentes**, UFSC, Campus Joinville.

---

## Visão geral

| Etapa | Linguagem | O que faz |
|---|---|---|
| `etl/` | Python | Gera e baixa as bases, limpa, divide em 10 folds e padroniza |
| `src/` | C | Treina e aplica o Perceptron em cada fold e taxa de aprendizado |
| `postprocessing/` | Python | Calcula as métricas e gera as figuras |

A troca de dados entre Python e C é feita por arquivos CSV sem cabeçalho e um `metadata.txt` com as dimensões de cada arquivo.

## Estrutura do projeto

```
Single-Layer-Perceptron-C/
├── config.json              # parâmetros centralizados (seed, folds, bases)
├── etl/
│   ├── extract.py           # gera a base sintética e baixa a base Pima
│   ├── transform.py         # limpeza, classes {-1,+1}, 10-fold, Z-score
│   ├── load.py              # exporta CSVs + metadata.txt para o C
│   └── run_etl.py           # orquestra o pipeline ETL
├── data/
│   ├── raw/                 # bases originais
│   └── processed/           # fold_<k>_train.csv, fold_<k>_test.csv, metadata.txt
├── src/
│   ├── perceptron.h         # estruturas Dataset/Perceptron e protótipos documentados
│   ├── perceptron.c         # leitura de dados, treino, predição, liberação de memória
│   └── main.c               # executa 4 bases × 3 taxas de aprendizado × 10 folds
├── postprocessing/
│   └── evaluate_and_plot.py # métricas (média ± desvio) e figuras
└── results/
    ├── <base>/              # logs de erro, predições e resumo dos pesos
    ├── figures/             # figuras em 300 DPI
    └── metrics_summary.csv  # tabela final de métricas
```

## Bases de dados

| Base | Amostras | Atributos | Classes | Separabilidade |
|---|---|---|---|---|
| Sintética 2D (`sintetica_2d_linear`) | 400 | 2 | 200 / 200 | Linearmente separável |
| UCI Pima Indians Diabetes (`uci_pima_diabetes_8d`) | 768 | 8 | 500 neg. / 268 pos. | Não linearmente separável |
| Sintética 2D sobreposta (`sintetica_2d_sobreposta`) | 400 | 2 | 200 / 200 | Não linearmente separável |
| Sintética 2D desbalanceada (`sintetica_2d_desbalanceada`) | 400 | 2 | 360 / 40 | Não linearmente separável |

- **Sintética 2D:** gerada com `make_blobs` (scikit-learn), centros em (−2,5; −2,5) e (2,5; 2,5), desvio padrão 0,75 e seed 42.
- **Sintéticas sobreposta e desbalanceada:** também geradas com `make_blobs`, com os mesmos parâmetros nas duas: centros em (−1; −1) e (1; 1), desvio padrão 1,0 e seed 42. A única diferença é a proporção das classes: 200/200 na sobreposta e 360/40 (90/10) na desbalanceada. Assim, o efeito do desbalanceamento fica isolado.
- **Pima Indians Diabetes:** base do NIDDK disponibilizada no UCI Machine Learning Repository. O download usa a cópia em [jbrownlee/Datasets](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv).

## O algoritmo

- **Classes bipolares:** d(n), y(n) ∈ {−1, +1}.
- **Saída:** y = sgn(u), com u = wᵀx + b (sgn(0) = +1).
- **Inicialização:** w(0) = 0 e b(0) = 0.
- **Regra de Rosenblatt (online):** w(n+1) = w(n) + η·(d(n) − y(n))·x(n). Quando há erro, (d − y) vale ±2.
- **Parada:** uma época completa sem erros (convergência) ou 1000 épocas.
- **Taxas de aprendizado testadas:** η ∈ {0,001; 0,01; 0,1}.

## Validação e métricas

- **Stratified 10-Fold Cross-Validation** (`seed = 42`).
- **Padronização Z-score** ajustada só no treino de cada fold, para evitar *data leakage*.
- **Métricas** (média ± desvio padrão nos 10 folds): acurácia, precisão, recall, F1 e AUC-ROC. A AUC usa o potencial contínuo `u`, que o programa em C salva antes da função sinal.

## Como executar

Todos os comandos devem ser executados **a partir da raiz do projeto**.

### 1. Dependências

- Compilador C (GCC / MinGW)
- Python 3.10+ com:

```powershell
pip install -r requirements.txt
```

### 2. ETL (gera `data/raw/` e `data/processed/`)

```powershell
python etl/run_etl.py
```

### 3. Compilar e executar o Perceptron

```powershell
gcc -O2 -Wall -std=c99 -o perceptron src/main.c src/perceptron.c
```

```powershell
.\perceptron.exe
```

As pastas `results/<base>/` de cada base (`sintetica_2d_linear`, `uci_pima_diabetes_8d`, `sintetica_2d_sobreposta` e `sintetica_2d_desbalanceada`) precisam existir antes de rodar o programa em C.

### 4. Métricas e figuras

```powershell
python postprocessing/evaluate_and_plot.py
```

## Resultados

| Base | Épocas | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Sintética 2D | 2 | 100,00% ± 0,00% | 100,00% ± 0,00% | 100,00% ± 0,00% | 100,00% ± 0,00% | 1,0000 ± 0,0000 |
| UCI Pima 8D | 1000 | 70,56% ± 5,12% | 58,36% ± 7,66% | 61,99% ± 8,89% | 59,50% ± 5,56% | 0,7370 ± 0,0750 |
| Sobreposta 200/200 | 1000 | 83,50% ± 5,72% | 80,26% ± 9,78% | 92,00% ± 9,80% | 84,81% ± 5,02% | 0,9370 ± 0,0327 |
| Desbalanceada 360/40 | 1000 | 96,50% ± 3,74% | 84,00% ± 19,60% | 85,00% ± 20,00% | 83,02% ± 17,32% | 0,9785 ± 0,0270 |

- **Sintética 2D:** zero erros de treino em 2 épocas em todos os folds, o que confirma o Teorema de Convergência do Perceptron. No teste foram 400 acertos em 400 amostras.
- **UCI Pima:** o treino chega ao limite de 1000 épocas e os erros oscilam entre 181 e 238 por época. Isso mostra que nenhum hiperplano separa as classes.
- **Desbalanceamento (360/40):** a acurácia sobe de 83,5% para 96,5%, mas um classificador que sempre responde −1 já teria 90%. Precisão, recall e F1 referem-se à classe +1, que é a minoritária. O recall dessa classe cai de 92% para 85% (34 de 40 detectados) e o viés final fica negativo, deslocando a fronteira em direção à minoria. O desvio padrão chega a ~20% porque cada fold de teste tem só 4 amostras positivas.
- **Taxa de aprendizado:** como w(0) = 0, η apenas multiplica os pesos e o viés finais. A sequência de erros, o número de épocas e as métricas são idênticos para os três valores de η.

Figuras em `results/figures/`:

| Arquivo | Conteúdo |
|---|---|
| `fig1_convergence.png` | Erros de treino por época (fold 0) |
| `fig2_decision_boundary_2d.png` | Reta de decisão aprendida na base 2D |
| `fig3a_confusion_matrix_sintetica.png` | Matriz de confusão agregada da base sintética |
| `fig3b_confusion_matrix_uci.png` | Matriz de confusão agregada da base Pima |
| `fig4_roc_curves.png` | Curvas ROC médias ± 1 desvio padrão |
| `fig5_bases_sobrepostas.png` | Bases sobreposta (200/200) e desbalanceada (360/40) |
| `fig6a_confusion_matrix_sobreposta.png` | Matriz de confusão agregada da base sobreposta |
| `fig6b_confusion_matrix_desbalanceada.png` | Matriz de confusão agregada da base desbalanceada |

## Referências

- ROSENBLATT, F. The perceptron: a probabilistic model for information storage and organization in the brain. *Psychological Review*, v. 65, n. 6, p. 386–408, 1958.
- HAYKIN, S. *Redes neurais: princípios e prática*. 2. ed. Porto Alegre: Bookman, 2001.
- NOVIKOFF, A. B. J. On convergence proofs on perceptrons. *Symposium on the Mathematical Theory of Automata*, v. 12, p. 615–622, 1962.
- SMITH, J. W. et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Symposium on Computer Applications in Medical Care*, p. 261–265, 1988.
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.

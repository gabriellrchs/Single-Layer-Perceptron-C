"""Pós-processamento: métricas de classificação e figuras dos experimentos.

Lê as predições e os logs gerados pelo programa em C (``results/``),
calcula as métricas médias nos 10 folds das quatro bases e salva as figuras em
``results/figures/``.

Uso (a partir da raiz do projeto)::

    python postprocessing/evaluate_and_plot.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Configuração visual limpa para figuras de artigo/slides
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 300,
})


def evaluate_dataset(dataset_name: str, learning_rates: list[float], n_folds: int) -> pd.DataFrame:
    """Calcula as métricas por fold e agrega média e desvio padrão.

    Para cada taxa de aprendizado, lê ``preds_lr<η>_fold<k>.csv`` de cada
    fold e calcula acurácia, precisão, recall e F1 (classe positiva = +1)
    e a AUC-ROC a partir do potencial contínuo ``u`` (``score_u``).

    Args:
        dataset_name: Nome da base (subpasta em ``results/``).
        learning_rates: Taxas de aprendizado avaliadas.
        n_folds: Número de folds da validação cruzada.

    Returns:
        DataFrame com uma linha por taxa de aprendizado e as colunas
        ``Dataset``, ``Learning_Rate``, ``Epochs_Mean``, ``Accuracy``,
        ``Precision``, ``Recall``, ``F1_Score`` e ``AUC_ROC`` (formatadas
        como "média ± desvio").
    """
    summary_df = pd.read_csv(f"results/{dataset_name}/summary_models.csv")
    records = []

    for lr in learning_rates:
        accs, precs, recs, f1s, aucs, epochs_list = [], [], [], [], [], []

        for fold in range(n_folds):
            pred_path = f"results/{dataset_name}/preds_lr{lr:.4f}_fold{fold}.csv"
            df_pred = pd.read_csv(pred_path)

            y_true = df_pred["y_true"].values
            y_pred = df_pred["y_pred"].values
            score_u = df_pred["score_u"].values

            accs.append(accuracy_score(y_true, y_pred))
            precs.append(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
            recs.append(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
            f1s.append(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
            aucs.append(roc_auc_score(y_true, score_u))

            ep = summary_df[(summary_df["learning_rate"] == lr) & (summary_df["fold"] == fold)]["epochs_run"].values[0]
            epochs_list.append(ep)

        records.append({
            "Dataset": dataset_name,
            "Learning_Rate": lr,
            "Epochs_Mean": np.mean(epochs_list),
            "Accuracy": f"{np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%",
            "Precision": f"{np.mean(precs)*100:.2f}% ± {np.std(precs)*100:.2f}%",
            "Recall": f"{np.mean(recs)*100:.2f}% ± {np.std(recs)*100:.2f}%",
            "F1_Score": f"{np.mean(f1s)*100:.2f}% ± {np.std(f1s)*100:.2f}%",
            "AUC_ROC": f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}",
        })

    return pd.DataFrame(records)


def plot_convergence(lr: float, out_dir: str) -> None:
    """Plota os erros de treino por época das duas bases (fold 0).

    Gera ``fig1_convergence.png`` com dois painéis: Sintética 2D e
    UCI Pima Diabetes 8D.

    Args:
        lr: Taxa de aprendizado cujos logs serão usados.
        out_dir: Pasta onde a figura será salva.

    Returns:
        None.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # 1. Base Sintética 2D
    df_syn = pd.read_csv(f"results/sintetica_2d_linear/errors_lr{lr:.4f}_fold0.csv")
    axes[0].plot(df_syn["epoch"], df_syn["errors"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].set_title("Base Sintética 2D (Linearmente Separável)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Erros de Classificação (Treino)")
    axes[0].set_xticks(df_syn["epoch"])
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Base Real UCI Pima Diabetes 8D (todas as épocas)
    df_uci = pd.read_csv(f"results/uci_pima_diabetes_8d/errors_lr{lr:.4f}_fold0.csv")
    axes[1].plot(df_uci["epoch"], df_uci["errors"], color="#d62728", linewidth=1, alpha=0.85)
    axes[1].set_title("Base UCI Pima Diabetes 8D (Não-Linearmente Separável)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Erros de Classificação (Treino)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_convergence.png"))
    plt.close()


def plot_decision_boundary_2d(lr: float, out_dir: str) -> None:
    """Plota os pontos de teste 2D e a reta de decisão aprendida (fold 0).

    A reta é w1·x1 + w2·x2 + b = 0, com os pesos lidos de
    ``summary_models.csv``. Gera ``fig2_decision_boundary_2d.png``.

    Args:
        lr: Taxa de aprendizado do modelo a ser plotado.
        out_dir: Pasta onde a figura será salva.

    Returns:
        None.
    """
    test_df = pd.read_csv("data/processed/sintetica_2d_linear/fold_0_test.csv", header=None, names=["x1", "x2", "y"])
    summary_df = pd.read_csv("results/sintetica_2d_linear/summary_models.csv")

    row = summary_df[(summary_df["learning_rate"] == lr) & (summary_df["fold"] == 0)].iloc[0]
    bias = float(row["bias"])
    w1, w2 = [float(w) for w in str(row["weights"]).split(";")]

    fig, ax = plt.subplots(figsize=(6.8, 5.2))

    class_neg = test_df[test_df["y"] == -1]
    class_pos = test_df[test_df["y"] == 1]

    ax.scatter(class_neg["x1"], class_neg["x2"], color="#1f77b4", label="Classe -1", edgecolors="k", s=50)
    ax.scatter(class_pos["x1"], class_pos["x2"], color="#ff7f0e", marker="s", label="Classe +1", edgecolors="k", s=50)

    # Reta de decisão: w1*x1 + w2*x2 + bias = 0  =>  x2 = -(w1*x1 + bias) / w2
    x1_vals = np.linspace(test_df["x1"].min() - 0.5, test_df["x1"].max() + 0.5, 200)
    x2_vals = -(w1 * x1_vals + bias) / w2
    ax.plot(x1_vals, x2_vals, "k--", linewidth=2, label="Fronteira de Decisão")

    ax.set_title(f"Fronteira de Decisão — Sintética 2D (Fold 0, η={lr})", pad=32)
    ax.set_xlabel("Atributo x1 (Padronizado)")
    ax.set_ylabel("Atributo x2 (Padronizado)")

    # Posiciona a legenda horizontalmente fora da área dos pontos (entre o título e o gráfico)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.savefig(os.path.join(out_dir, "fig2_decision_boundary_2d.png"), bbox_inches="tight")
    plt.close()


def plot_confusion_matrix_dataset(
    dataset_name: str,
    title: str,
    class_labels: list[str],
    lr: float,
    n_folds: int,
    out_path: str,
) -> None:
    """Gera a matriz de confusão agregada dos folds de uma base.

    Junta as predições de teste de todos os folds e plota a matriz
    (linhas = classe real, colunas = classe prevista, ordem [-1, +1]).

    Args:
        dataset_name: Nome da base (subpasta em ``results/``).
        title: Título exibido na figura.
        class_labels: Rótulos das classes -1 e +1, nessa ordem.
        lr: Taxa de aprendizado cujas predições serão usadas.
        n_folds: Número de folds a agregar.
        out_path: Caminho completo do PNG de saída.

    Returns:
        None.
    """
    all_true, all_pred = [], []
    for fold in range(n_folds):
        df_pred = pd.read_csv(f"results/{dataset_name}/preds_lr{lr:.4f}_fold{fold}.csv")
        all_true.extend(df_pred["y_true"].values)
        all_pred.extend(df_pred["y_pred"].values)

    cm = confusion_matrix(all_true, all_pred, labels=[-1, 1])
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)

    ax.set_title(f"{title} (10 Folds, η={lr})", pad=12)
    ax.set_xlabel("Classe Prevista")
    ax.set_ylabel("Classe Real")

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_overlap_datasets(out_dir: str) -> None:
    """Plota lado a lado as bases sobreposta balanceada e desbalanceada.

    Usa os dados brutos de ``data/raw/``. As duas bases têm os mesmos
    centros e desvio padrão; só a proporção das classes muda (200/200 e
    360/40). Gera ``fig5_bases_sobrepostas.png``.

    Args:
        out_dir: Pasta onde a figura será salva.

    Returns:
        None.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    datasets = [
        ("sintetica_2d_sobreposta", "Sobreposta Balanceada (200 / 200)"),
        ("sintetica_2d_desbalanceada", "Sobreposta Desbalanceada (360 / 40)"),
    ]

    for idx, (ds_name, title) in enumerate(datasets):
        df_raw = pd.read_csv(f"data/raw/{ds_name}_raw.csv")
        class_neg = df_raw[df_raw["target"] == 0]
        class_pos = df_raw[df_raw["target"] == 1]

        axes[idx].scatter(class_neg["x1"], class_neg["x2"], color="#1f77b4", label="Classe -1", edgecolors="k", s=30)
        axes[idx].scatter(class_pos["x1"], class_pos["x2"], color="#ff7f0e", marker="s", label="Classe +1", edgecolors="k", s=30)
        axes[idx].set_title(title)
        axes[idx].set_xlabel("Atributo x1")
        axes[idx].grid(True, linestyle="--", alpha=0.5)
        axes[idx].legend(loc="upper left", fontsize=9)

    axes[0].set_ylabel("Atributo x2")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig5_bases_sobrepostas.png"))
    plt.close()


def plot_roc_curves(lr: float, n_folds: int, out_dir: str) -> None:
    """Plota a curva ROC média (± 1 desvio padrão) das duas bases.

    As curvas de cada fold são interpoladas em uma grade comum de FPR e
    então promediadas. Usa o potencial ``u`` como escore. Gera
    ``fig4_roc_curves.png``.

    Args:
        lr: Taxa de aprendizado cujas predições serão usadas.
        n_folds: Número de folds.
        out_dir: Pasta onde a figura será salva.

    Returns:
        None.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    datasets = [
        ("sintetica_2d_linear", "Sintética 2D"),
        ("uci_pima_diabetes_8d", "UCI Pima Diabetes 8D"),
    ]

    mean_fpr = np.linspace(0, 1, 200)

    for idx, (ds_name, title) in enumerate(datasets):
        tprs, aucs = [], []
        for fold in range(n_folds):
            df_pred = pd.read_csv(f"results/{ds_name}/preds_lr{lr:.4f}_fold{fold}.csv")
            fpr, tpr, _ = roc_curve(df_pred["y_true"], df_pred["score_u"], pos_label=1)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(roc_auc_score(df_pred["y_true"], df_pred["score_u"]))

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)

        axes[idx].plot(
            mean_fpr,
            mean_tpr,
            color="#2ca02c",
            lw=2,
            label=f"ROC Média (AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f})",
        )
        axes[idx].fill_between(
            mean_fpr,
            np.maximum(mean_tpr - std_tpr, 0),
            np.minimum(mean_tpr + std_tpr, 1),
            color="#2ca02c",
            alpha=0.2,
            label="±1 Desvio Padrão",
        )
        axes[idx].plot([0, 1], [0, 1], "k--", lw=1, label="Classificador Aleatório")
        axes[idx].set_title(f"Curva ROC (10 Folds) — {title}")
        axes[idx].set_xlabel("Taxa de Falsos Positivos (FPR)")
        axes[idx].set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
        axes[idx].legend(loc="lower right", fontsize=9)
        axes[idx].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_roc_curves.png"))
    plt.close()


def main():
    """Calcula as métricas das quatro bases e gera todas as figuras.

    Salva ``results/metrics_summary.csv`` e as figuras em
    ``results/figures/`` (η = 0,01 como referência dos gráficos).

    Returns:
        None.
    """
    learning_rates = [0.001, 0.01, 0.1]
    n_folds = 10
    figures_dir = "results/figures"
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Calcula tabelas de métricas
    df_res_syn = evaluate_dataset("sintetica_2d_linear", learning_rates, n_folds)
    df_res_uci = evaluate_dataset("uci_pima_diabetes_8d", learning_rates, n_folds)
    df_res_ovl = evaluate_dataset("sintetica_2d_sobreposta", learning_rates, n_folds)
    df_res_imb = evaluate_dataset("sintetica_2d_desbalanceada", learning_rates, n_folds)
    full_summary = pd.concat([df_res_syn, df_res_uci, df_res_ovl, df_res_imb], ignore_index=True)

    print("\n================ RESUMO DAS MÉTRICAS (10-FOLD CV) ================\n")
    print(full_summary.to_string(index=False))
    full_summary.to_csv("results/metrics_summary.csv", index=False)

    # 2. Gera gráficos utilizando eta = 0.01 como referência
    ref_lr = 0.01
    plot_convergence(ref_lr, figures_dir)
    plot_decision_boundary_2d(ref_lr, figures_dir)

    plot_confusion_matrix_dataset(
        dataset_name="sintetica_2d_linear",
        title="Matriz de Confusão — Sintética 2D",
        class_labels=["Classe -1", "Classe +1"],
        lr=ref_lr,
        n_folds=n_folds,
        out_path=os.path.join(figures_dir, "fig3a_confusion_matrix_sintetica.png"),
    )

    plot_confusion_matrix_dataset(
        dataset_name="uci_pima_diabetes_8d",
        title="Matriz de Confusão — UCI Pima Diabetes 8D",
        class_labels=["Negativo (-1)", "Positivo (+1)"],
        lr=ref_lr,
        n_folds=n_folds,
        out_path=os.path.join(figures_dir, "fig3b_confusion_matrix_uci.png"),
    )

    plot_roc_curves(ref_lr, n_folds, figures_dir)

    # 3. Experimento de desbalanceamento: mesmas distribuições, proporções 50/50 e 90/10
    plot_overlap_datasets(figures_dir)

    plot_confusion_matrix_dataset(
        dataset_name="sintetica_2d_sobreposta",
        title="Matriz de Confusão — Sobreposta 200/200",
        class_labels=["Classe -1", "Classe +1"],
        lr=ref_lr,
        n_folds=n_folds,
        out_path=os.path.join(figures_dir, "fig6a_confusion_matrix_sobreposta.png"),
    )

    plot_confusion_matrix_dataset(
        dataset_name="sintetica_2d_desbalanceada",
        title="Matriz de Confusão — Desbalanceada 360/40",
        class_labels=["Classe -1", "Classe +1"],
        lr=ref_lr,
        n_folds=n_folds,
        out_path=os.path.join(figures_dir, "fig6b_confusion_matrix_desbalanceada.png"),
    )

    print(f"\nGráficos salvos com sucesso em: {figures_dir}/")


if __name__ == "__main__":
    main()
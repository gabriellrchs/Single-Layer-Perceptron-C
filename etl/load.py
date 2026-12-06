"""Etapa de carga (L do ETL): exporta os folds em formato legível pelo C."""
import os

def load_folds_for_c(folds_data: list[dict], dataset_name: str, processed_dir: str) -> None:
    """Salva os folds em CSV sem cabeçalho e gera o ``metadata.txt``.

    Para cada fold grava ``fold_<k>_train.csv`` e ``fold_<k>_test.csv``
    (apenas números separados por vírgula, 6 casas decimais, classe na
    última coluna). O ``metadata.txt`` lista ``nome_arquivo,linhas,atributos``
    de cada arquivo, para o programa em C alocar a memória exata.

    Args:
        folds_data: Lista de folds retornada por ``transform_and_split``.
        dataset_name: Nome da base; vira a subpasta de saída.
        processed_dir: Pasta raiz dos dados processados (ex.: ``data/processed``).

    Returns:
        None. Os arquivos são gravados em ``<processed_dir>/<dataset_name>/``.
    """
    out_dir = os.path.join(processed_dir, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    meta_lines = []

    for item in folds_data:
        fold = item["fold"]
        train_df = item["train"]
        test_df = item["test"]
        n_features = item["n_features"]

        train_file = f"fold_{fold}_train.csv"
        test_file = f"fold_{fold}_test.csv"

        # Salva sem índice e sem cabeçalho (apenas números separados por vírgula)
        train_df.to_csv(
            os.path.join(out_dir, train_file),
            index=False,
            header=False,
            float_format="%.6f",
        )
        test_df.to_csv(
            os.path.join(out_dir, test_file),
            index=False,
            header=False,
            float_format="%.6f",
        )

        # Registra nome_do_arquivo,quantidade_de_linhas,quantidade_de_features
        meta_lines.append(f"{train_file},{len(train_df)},{n_features}")
        meta_lines.append(f"{test_file},{len(test_df)},{n_features}")

    meta_path = os.path.join(out_dir, "metadata.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("\n".join(meta_lines) + "\n")
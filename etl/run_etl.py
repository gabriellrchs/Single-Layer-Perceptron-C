"""Orquestra o pipeline ETL completo das duas bases de dados.

Uso (a partir da raiz do projeto)::

    python etl/run_etl.py
"""
import json
from extract import extract_synthetic_2d, extract_uci_dataset
from transform import transform_and_split
from load import load_folds_for_c


def main():
    """Executa extração, transformação e carga das bases sintética e UCI.

    Lê os parâmetros do ``config.json`` (pastas, número de folds e semente)
    e gera os folds em ``data/processed/<base>/``.

    Returns:
        None.
    """
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    raw_dir = cfg["paths"]["raw_dir"]
    processed_dir = cfg["paths"]["processed_dir"]
    n_splits = cfg["n_splits"]
    seed = cfg["random_seed"]

    # Pipeline Base Sintética 2D
    df_syn = extract_synthetic_2d(cfg, raw_dir)
    folds_syn = transform_and_split(df_syn, n_splits, seed)
    load_folds_for_c(folds_syn, cfg["synthetic_dataset"]["name"], processed_dir)

    # Pipeline Base Real UCI Pima Diabetes (8D)
    df_uci = extract_uci_dataset(cfg, raw_dir)
    folds_uci = transform_and_split(df_uci, n_splits, seed)
    load_folds_for_c(folds_uci, cfg["uci_dataset"]["name"], processed_dir)


if __name__ == "__main__":
    main()
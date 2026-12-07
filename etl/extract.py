"""Etapa de extração (E do ETL): obtém as bases de dados brutas.

Gera as bases sintéticas 2D com ``make_blobs`` e baixa a base real
Pima Indians Diabetes, salvando todas em ``data/raw/``.
"""
import os
import requests
import pandas as pd
from sklearn.datasets import make_blobs

def extract_synthetic_2d(cfg: dict, raw_dir: str, dataset_key: str = "synthetic_dataset") -> pd.DataFrame:
    """Gera uma base sintética 2D com ``make_blobs`` e a salva em CSV.

    Usa ``sklearn.datasets.make_blobs`` com os centros, o desvio padrão e a
    quantidade de amostras definidos em ``config.json``. O arquivo é salvo
    como ``<raw_dir>/<nome>_raw.csv``, com cabeçalho ``x1,x2,target``.

    ``n_samples`` pode ser um inteiro (total, dividido igualmente entre as
    classes) ou uma lista com a quantidade de cada classe, por exemplo
    ``[360, 40]`` para uma base desbalanceada 90/10.

    Args:
        cfg: Configuração lida do ``config.json``. Usa ``random_seed`` e a
            seção indicada por ``dataset_key`` (``name``, ``n_samples``,
            ``centers``, ``cluster_std``).
        raw_dir: Pasta onde o CSV bruto será gravado (criada se não existir).
        dataset_key: Chave da seção da base no ``config.json``. Opções:
            ``synthetic_dataset`` (separável), ``synthetic_overlap_dataset``
            (sobreposta, 50/50) e ``synthetic_imbalanced_dataset``
            (sobreposta, 90/10).

    Returns:
        DataFrame com as colunas ``x1``, ``x2`` e ``target`` (classes 0 e 1,
        na ordem dos centros).
    """
    syn_cfg = cfg[dataset_key]

    X, y = make_blobs(
        n_samples= syn_cfg["n_samples"],
        n_features= 2,
        centers= syn_cfg["centers"],
        cluster_std= syn_cfg["cluster_std"],
        random_state= cfg["random_seed"]
    )

    df = pd.DataFrame(X, columns=["x1", "x2"])
    df["target"] = y.astype(int)

    os.makedirs(raw_dir, exist_ok=True)
    raw_path = os.path.join(raw_dir, f"{syn_cfg['name']}_raw.csv")
    df.to_csv(raw_path, index=False)

    return df

def extract_uci_dataset(cfg: dict, raw_dir: str) -> pd.DataFrame:
    """Baixa a base real (Pima Indians Diabetes) e a salva em CSV.

    Faz o download da URL definida em ``config.json``, grava o arquivo
    original em ``<raw_dir>/<nome>_raw.csv`` e o lê com os nomes de coluna
    configurados, renomeando a coluna ``class`` para ``target``.

    Args:
        cfg: Configuração lida do ``config.json``. Usa a chave
            ``uci_dataset`` (``name``, ``url``, ``columns``).
        raw_dir: Pasta onde o CSV bruto será gravado (criada se não existir).

    Returns:
        DataFrame com os 8 atributos clínicos e a coluna ``target``
        (0 = negativo, 1 = positivo).

    Raises:
        requests.HTTPError: Se o download retornar status de erro.
        requests.RequestException: Se a conexão falhar ou passar de 15 s.
    """
    uci_cfg = cfg["uci_dataset"]

    os.makedirs(raw_dir, exist_ok=True)
    raw_path = os.path.join(raw_dir, f"{uci_cfg['name']}_raw.csv")

    response = requests.get(uci_cfg["url"], timeout=15)
    response.raise_for_status()

    with open(raw_path, "wb") as f:
        f.write(response.content)

    df = pd.read_csv(raw_path, header=None, names=uci_cfg["columns"])
    df = df.rename(columns={"class": "target"})
    df["target"] = df["target"].astype(int)

    return df


if __name__ == "__main__":
    import json
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    df1 = extract_synthetic_2d(config, config["paths"]["raw_dir"])
    print(df1.head(3))

    df2 = extract_uci_dataset(config, config["paths"]["raw_dir"])
    print(df2.head(3))    
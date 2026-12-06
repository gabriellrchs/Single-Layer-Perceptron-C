import os
import requests
import pandas as pd
from sklearn.datasets import make_blobs

def extract_synthetic_2d(cfg: dict, raw_dir: str) -> pd.DataFrame:
    syn_cfg = cfg["synthetic_dataset"]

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
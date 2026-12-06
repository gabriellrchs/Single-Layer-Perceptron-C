import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def transform_and_split(df: pd.DataFrame, n_splits: int, seed: int) -> list[dict]:
    # Remove nulos e duplicatas
    df_clean = df.dropna().drop_duplicates().reset_index(drop=True)

    # Separa features (X) e alvo (y)
    feature_cols = [col for col in df_clean.columns if col != "target"]
    X = df_clean[feature_cols].values
    y = df_clean["target"].replace({0: -1, 1: 1}).astype(int).values

    # Configura o K-Fold estratificado
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds_data = []

    # Para cada fold, separa treino/teste e aplica StandardScaler
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Remonta os DataFrames já normalizados para facilitar a exportação
        train_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
        train_df["target"] = y_train

        test_df = pd.DataFrame(X_test_scaled, columns=feature_cols)
        test_df["target"] = y_test

        folds_data.append({
            "fold": fold_idx,
            "train": train_df,
            "test": test_df,
            "n_features": len(feature_cols),
        })

    return folds_data
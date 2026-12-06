"""Etapa de transformação (T do ETL): limpeza, rótulos bipolares e folds.

Divide cada base em K folds estratificados e padroniza os atributos
(Z-score) usando apenas os dados de treino de cada fold.
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def transform_and_split(df: pd.DataFrame, n_splits: int, seed: int) -> list[dict]:
    """Limpa a base, converte as classes para {-1, +1} e gera os folds.

    Passos:
        1. Remove linhas com valores nulos e linhas duplicadas.
        2. Converte o alvo de {0, 1} para a convenção bipolar {-1, +1}.
        3. Divide em ``n_splits`` folds com ``StratifiedKFold`` (com
           embaralhamento), mantendo a proporção das classes.
        4. Em cada fold, ajusta o ``StandardScaler`` só no treino e aplica
           no treino e no teste, evitando vazamento de dados (data leakage).

    Args:
        df: Base bruta com as colunas de atributos e a coluna ``target``.
        n_splits: Número de folds da validação cruzada (ex.: 10).
        seed: Semente do embaralhamento, para resultados reprodutíveis.

    Returns:
        Lista com um dicionário por fold, contendo:
            - ``fold`` (int): índice do fold, de 0 a ``n_splits - 1``.
            - ``train`` (DataFrame): treino padronizado + coluna ``target``.
            - ``test`` (DataFrame): teste padronizado + coluna ``target``.
            - ``n_features`` (int): número de atributos de entrada.
    """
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
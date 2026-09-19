import pandas as pd
from constants import DOMAIN_COLUMNS
from inductive_clustering import inductive_prototype_pipeline


def run_pipeline_per_domain(X, df_valid, n_shots=5):
    faltando = [c for c in DOMAIN_COLUMNS if c not in df_valid.columns]
    if faltando:
        raise KeyError(
            f"Colunas de domínio ausentes no CSV: {faltando}. "
            f"Etapa 11 do relatório exige agrupar por ambiente e banda."
        )

    resultados_por_dominio = []

    for (ambiente, banda), df_dominio in df_valid.groupby(DOMAIN_COLUMNS, sort=False):
        rotulo_dominio = f"[{ambiente} / {banda}]"

        posicoes = df_valid.index.get_indexer(df_dominio.index)
        resultado = inductive_prototype_pipeline(
            X[posicoes],
            df_dominio['collective_activity'].values,
            n_shots=n_shots,
            domain_label=rotulo_dominio,
        )

        if resultado is None:
            continue

        df_test_dominio = df_dominio.iloc[resultado["test_index"]].copy()
        df_test_dominio['predicted'] = resultado["y_pred"]
        df_test_dominio['correct'] = df_test_dominio['collective_activity'] == df_test_dominio['predicted']

        resultados_por_dominio.append(df_test_dominio)

    if not resultados_por_dominio:
        return None

    return pd.concat(resultados_por_dominio)
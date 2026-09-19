import pandas as pd
from constants import DOMAIN_COLUMNS
from inductive_clustering import inductive_prototype_pipeline


def pd_concat_preserve(dataframes):
    return pd.concat(dataframes, axis=0)


def run_pipeline_per_domain(X, df_valid, n_shots=5):
    faltando = [c for c in DOMAIN_COLUMNS if c not in df_valid.columns]
    if faltando:
        raise KeyError(
            f"Colunas de domínio ausentes no CSV: {faltando}. "
            f"Etapa 11 do relatório exige agrupar por ambiente e banda."
        )

    resultados_por_dominio = []

    grupos = df_valid.groupby(DOMAIN_COLUMNS, sort=False)

    for chave_dominio, df_dominio in grupos:
        ambiente, banda = chave_dominio
        rotulo_dominio = f"[{ambiente} / {banda}]"

        posicoes = df_valid.index.get_indexer(df_dominio.index)
        X_dominio = X[posicoes]
        y_dominio = df_dominio['collective_activity'].values

        resultado = inductive_prototype_pipeline(
            X_dominio, y_dominio, n_shots=n_shots, domain_label=rotulo_dominio
        )

        if resultado is None:
            continue

        indices_originais = df_dominio.index[resultado["test_index"]]
        df_test_dominio = df_dominio.loc[indices_originais].copy()
        df_test_dominio['predicted'] = resultado["y_pred"]
        df_test_dominio['correct'] = df_test_dominio['collective_activity'] == df_test_dominio['predicted']

        resultados_por_dominio.append(df_test_dominio)

    if not resultados_por_dominio:
        return None

    df_test = pd_concat_preserve(resultados_por_dominio)

    return df_test
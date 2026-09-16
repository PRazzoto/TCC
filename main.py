from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np
import os

from extract_signal_features import extract_signal_features

from inductive_clustering import inductive_prototype_pipeline

from generate_metadata import generate_metadata
from generate_results import generate_results
from load_csi_matrices import load_csi_matrix
from parse_arguments import parse_arguments
from process_labels import process_labels_holdout

from linear_detrending import linear_detrending
from apply_imputation import apply_imputation
from log_compression import log_compression
from mad_clipping import mad_clipping

from adjacent_subcarrier_ratio import adjacent_subcarrier_ratio
from calculate_phase_distance import calculate_phase_distance
from remove_packet_rotation import remove_packet_rotation
from project_unit_circle import project_unit_circle

from apply_filter_and_aggregate import apply_filter_and_aggregate

CSV_PATH = "data/annotations.csv"
CSI_BASE_DIR = "data/wifi_csi/mat"
CACHE_FILE = "data/features_cache.npz"


def process_single_file(args):
    idx_df, label, base_dir = args
    

    H = load_csi_matrix(label, base_dir)
    if H is None:
        return None

    T = H.shape[0]
    fs = T / 3.0

    # --- RAMO DA AMPLITUDE ---
    A = np.abs(H) 
    A = apply_imputation(A)
    A = log_compression(A)
    A = linear_detrending(A)
    A = mad_clipping(A)
    A = A.reshape(A.shape[0], 9, 30)
    A_filt = apply_filter_and_aggregate(A)
    
    # --- RAMO DA FASE SANITIZADA ---
    U = project_unit_circle(H)
    R = adjacent_subcarrier_ratio(U)
    R_c = remove_packet_rotation(R)
    D = calculate_phase_distance(R_c)
    # Mesma correção do ramo de amplitude, pelo mesmo motivo.
    D = D.reshape(D.shape[0], 9, 30)
    D_filt = apply_filter_and_aggregate(D)
    
    features_amplitude, nomes_amplitude = extract_signal_features(A_filt, fs)
    features_fase, nomes_fase = extract_signal_features(D_filt, fs)

    features_combinadas = np.concatenate([features_amplitude, features_fase])

    return (idx_df, features_combinadas)


DOMAIN_COLUMNS = ['environment', 'wifi_band']


def run_pipeline_per_domain(X, df_valid, n_shots=5):
    print(f"3. Treinando pipeline Indutivo por domínio (PCA + K-Means + Protótipo, {n_shots}-shot)...")

    y_full = df_valid['collective_activity'].values
    print(f"   -> Encontradas {len(np.unique(y_full))} classes únicas na base.")

    faltando = [c for c in DOMAIN_COLUMNS if c not in df_valid.columns]
    if faltando:
        raise KeyError(
            f"Colunas de domínio ausentes no CSV: {faltando}. "
            f"Etapa 11 do relatório exige agrupar por ambiente e banda."
        )

    resultados_por_dominio = []

    grupos = df_valid.groupby(DOMAIN_COLUMNS, sort=False)
    print(f"   -> {grupos.ngroups} domínios encontrados (esperado: até 3 ambientes x 2 bandas = 6).")

    for chave_dominio, df_dominio in grupos:
        ambiente, banda = chave_dominio
        rotulo_dominio = f"[{ambiente} / {banda}]"

        posicoes = df_valid.index.get_indexer(df_dominio.index)
        X_dominio = X[posicoes]
        y_dominio = df_dominio['collective_activity'].values

        print(f"\n   -> Domínio {rotulo_dominio}: {len(df_dominio)} gravações, "
              f"{len(np.unique(y_dominio))} classes.")

        resultado = inductive_prototype_pipeline(
            X_dominio, y_dominio, n_shots=n_shots, domain_label=rotulo_dominio
        )

        if resultado is None:
            print(f"      (domínio {rotulo_dominio} ignorado -- ver aviso acima)")
            continue

        indices_originais = df_dominio.index[resultado["test_index"]]
        df_test_dominio = df_dominio.loc[indices_originais].copy()
        df_test_dominio['predicted'] = resultado["y_pred"]
        df_test_dominio['correct'] = df_test_dominio['collective_activity'] == df_test_dominio['predicted']

        acc_dominio = df_test_dominio['correct'].mean() * 100
        print(f"      Acurácia do domínio {rotulo_dominio}: {acc_dominio:.2f}% "
              f"({len(df_test_dominio)} gravações avaliadas)")

        resultados_por_dominio.append(df_test_dominio)

    if not resultados_por_dominio:
        print("\n=> Nenhum domínio produziu resultados avaliáveis.")
        return None

    df_test = pd_concat_preserve(resultados_por_dominio)

    acuracia_global = df_test['correct'].mean() * 100
    print(f"\n=> Resultado consolidado (todos os domínios) {n_shots}-shot: "
          f"{acuracia_global:.2f}% de acurácia sobre {len(df_test)} gravações.")

    return df_test


def pd_concat_preserve(dataframes):
    import pandas as pd
    return pd.concat(dataframes, axis=0)


def main():
    args = parse_arguments()
    df = process_labels_holdout(CSV_PATH, limit=args.limit)

    X = []
    valid_indices = []

    N_FEATURES_ESPERADO = 354

    cache_valido = False
    if os.path.exists(CACHE_FILE) and not args.limit:
        print(f"1. Cache detectado! Verificando compatibilidade de '{CACHE_FILE}'...")
        data = np.load(CACHE_FILE, allow_pickle=True)
        X_cache = data['X']
        valid_indices_cache = data['valid_indices']

        if X_cache.ndim == 2 and X_cache.shape[1] == N_FEATURES_ESPERADO:
            X = X_cache
            valid_indices = valid_indices_cache
            cache_valido = True
            print(f"   Cache compatível ({X.shape[1]} features). Carregamento instantâneo concluído.\n")
        else:
            dim_encontrada = X_cache.shape[1] if X_cache.ndim == 2 else "desconhecida"
            print(f"   [AVISO] Cache tem {dim_encontrada} features, mas o código atual produz "
                  f"{N_FEATURES_ESPERADO}. Cache OBSOLETO -- reprocessando do zero.\n")

    if not cache_valido:
        print("1. Processando matrizes brutas em PARALELO (Isto pode levar alguns minutos)...")
        
        tasks = [(idx_df, row['label'], CSI_BASE_DIR) for idx_df, row in df.iterrows()]
        
        with ProcessPoolExecutor(max_workers=None) as executor:
            futures = [executor.submit(process_single_file, t) for t in tasks]
            
            for future in tqdm(as_completed(futures), total=len(tasks), desc="Extraindo Sinais"):
                result = future.result()
                if result is not None:
                    idx_df, features = result
                    valid_indices.append(idx_df)
                    X.append(features)
        
        X = np.array(X)
        valid_indices = np.array(valid_indices)
        
        if not args.limit:
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            np.savez(CACHE_FILE, X=X, valid_indices=valid_indices)
            print(f"\n2. Processamento concluído. Cache salvo em '{CACHE_FILE}'.")
        else:
            print("\n2. Processamento concluído (Cache ignorado pois um limite de teste foi usado).")
    
    df_valid = df.loc[valid_indices].copy()
    for n_shots in (1, 3, 5):
        print(f"\n3. Executando calibração {n_shots}-shot...")
        df_test = run_pipeline_per_domain(X, df_valid, n_shots=n_shots)

        print(f"\n4. Gerando relatórios e exportando ({n_shots}-shot)...")
        metadata, results_dir = generate_metadata()
        results_dir = f"{results_dir}_{n_shots}shot"
        metadata["n_shots"] = n_shots
        generate_results(df_test, metadata, results_dir)


if __name__ == "__main__":
    main()
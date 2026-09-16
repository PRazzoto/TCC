import os
from datetime import datetime

def generate_metadata():
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join("results", f"run_{run_timestamp}")
    
    pipeline_metadata = [
        "apply_imputation",
        "apply_log_compression",
        "apply_linear_detrending",
        "apply_clipping",
        "apply_butterworth_filter_and_aggregate",
        # ramo de fase sanitizada (Etapas 14-16 do relatório):
        "project_unit_circle",
        "adjacent_subcarrier_ratio",
        "remove_packet_rotation",
        "calculate_phase_distance",
    ]
    
    return {
        "data_hora": run_timestamp,
        "escopo": "gravações holdout com number_of_users em {2, 4, 5}, "
                  "rótulo por unanimidade entre usuários",
        "algoritmos_pre_processamento": pipeline_metadata,
        "extrator_caracteristicas": "177 features por ramo (estatísticas robustas, "
                                     "espectro global, forma espectral, evolução "
                                     "temporal, correlação espacial) x 2 ramos "
                                     "(amplitude + fase) = 354 features por gravação",
        "encoder": "PCA congelada, 24 componentes, sem whitening (Etapa 7)",
        "clustering_anonimo": "K-Means, K=9, 100 inicializações, semente 20260722 (Etapa 8)",
        "modelo_classificacao": "Protótipo médio por classe + argmin de distância "
                                 "euclidiana, calibração few-shot (Etapa 9)",
        "escopo_dos_modelos": "um modelo indutivo isolado por domínio "
                              "(environment, wifi_band) -- Etapa 11",
    }, results_dir
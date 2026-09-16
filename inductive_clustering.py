"""
inductive_clustering.py

Implementa as Etapas 6, 7, 8 e 9 do relatório técnico:

  Etapa 6 - Normalização robusta (escala interquantil Q90-Q10)
  Etapa 7 - Encoder indutivo com PCA (sem whitening, SVD completa, congelado)
  Etapa 8 - Descoberta de grupos anônimos (K-Means, K=9, 100 inicializações,
            semente fixa 20260722) -- treinado SEM olhar os rótulos
  Etapa 9 - Calibração few-shot por protótipo médio: os rótulos só entram
            para nomear o espaço já aprendido, não para treinar um classificador

Diferença deliberada em relação à versão anterior do pipeline: aqui não há
NENHUM `.fit()` supervisionado. O PCA e o K-Means são ajustados nos embeddings
crus; o rótulo aparece só na hora de calcular os protótipos e no argmin final.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

KMEANS_SEED = 20260722  # semente fixa da Etapa 8 -- distinta da seed=42 usada alhures
KMEANS_N_CLUSTERS = 9   # número de atividades conhecido; limitação explícita (Etapa 8)
KMEANS_N_INIT = 100
PCA_N_COMPONENTS = 24


def robust_normalization(X_train, X_apply):
    """
    Etapa 6: escala interquantil Q90-Q10. Sem corte adicional -- o corte em
    [-8, 8] pertence à implementação histórica citada no relatório, não à
    Etapa 6 desta branch, e foi removido daqui por esse motivo.
    Estatísticas (mediana, Q10, Q90) vêm SOMENTE de X_train.
    X_apply pode ser o próprio X_train (para ajustar) ou dados novos a normalizar
    com as mesmas estatísticas já congeladas.
    """
    q10 = np.percentile(X_train, 10, axis=0)
    q90 = np.percentile(X_train, 90, axis=0)
    mediana = np.median(X_train, axis=0)

    scale = q90 - q10
    scale[scale == 0] = 1.0  # fallback do relatório: "escala é substituída por 1"

    X_train_norm = (X_train - mediana) / scale
    X_apply_norm = (X_apply - mediana) / scale

    return X_train_norm, X_apply_norm, {"mediana": mediana, "scale": scale}


def fit_pca_encoder(X_norm, n_components=PCA_N_COMPONENTS, verbose_label=""):
    """
    Etapa 7: PCA congelada, sem whitening, SVD completa.
    Reduz n_components se a amostra ou o número de features do domínio for
    menor que 24 -- isso é esperado em domínios pequenos (grupos de 9 ou 18
    gravações citados na Etapa 11) e é sinalizado explicitamente, porque muda
    a comparabilidade do resultado daquele domínio com o restante.
    """
    n_amostras, n_features = X_norm.shape
    n_components_efetivo = min(n_components, n_amostras, n_features)

    if n_components_efetivo < n_components:
        print(
            f"   [AVISO{(' ' + verbose_label) if verbose_label else ''}] "
            f"PCA reduzida de {n_components} para {n_components_efetivo} "
            f"componentes (domínio com {n_amostras} amostras x {n_features} features)."
        )

    pca = PCA(n_components=n_components_efetivo, svd_solver="full",
              whiten=False, random_state=42)
    pca.fit(X_norm)
    return pca


def fit_anonymous_clusters(Z, n_clusters=KMEANS_N_CLUSTERS,
                            n_init=KMEANS_N_INIT, seed=KMEANS_SEED,
                            verbose_label=""):
    """
    Etapa 8: K-Means treinado SEM rótulos, sobre os embeddings de treino.
    Se o domínio tiver menos amostras que clusters, reduz K e avisa --
    K=9 pressupõe pelo menos 9 gravações distintas no domínio.
    """
    n_amostras = Z.shape[0]
    n_clusters_efetivo = min(n_clusters, n_amostras)

    if n_clusters_efetivo < n_clusters:
        print(
            f"   [AVISO{(' ' + verbose_label) if verbose_label else ''}] "
            f"K-Means reduzido de K={n_clusters} para K={n_clusters_efetivo} "
            f"(domínio com apenas {n_amostras} amostras de treino)."
        )

    kmeans = KMeans(
        n_clusters=n_clusters_efetivo,
        n_init=n_init,
        random_state=seed,
    )
    kmeans.fit(Z)
    return kmeans


def get_few_shot_indices(y, n_shots, random_state=42):
    """
    Seleção determinística de 's' exemplos rotulados por classe para calibração.
    O restante de cada classe forma o conjunto de avaliação.
    (Mantido igual à versão anterior -- essa parte já batia com o relatório.)
    """
    np.random.seed(random_state)
    train_indices = []
    test_indices = []

    for classe in np.unique(y):
        idx_classe = np.where(y == classe)[0]
        np.random.shuffle(idx_classe)

        train_indices.extend(idx_classe[:n_shots])
        test_indices.extend(idx_classe[n_shots:])

    return np.array(train_indices), np.array(test_indices)


def compute_prototypes(Z_calib, y_calib):
    """
    Etapa 9: protótipo p_k = média dos embeddings dos 's' exemplos rotulados
    da classe k. Aqui é onde o rótulo entra pela primeira vez -- não antes.
    """
    prototypes = {}
    for classe in np.unique(y_calib):
        mask = y_calib == classe
        prototypes[classe] = Z_calib[mask].mean(axis=0)
    return prototypes


def classify_by_prototype(Z_query, prototypes):
    """
    Etapa 9: atividade(x) = argmin_k ||z(x) - p_k||_2
    Não é um classificador treinado -- é uma busca de vizinho mais próximo
    entre o embedding da amostra e os protótipos calculados.
    """
    classes = list(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in classes])  # (n_classes, n_dims)

    # distância euclidiana de cada query a cada protótipo
    dists = np.linalg.norm(
        Z_query[:, np.newaxis, :] - proto_matrix[np.newaxis, :, :], axis=2
    )  # (n_queries, n_classes)

    pred_idx = np.argmin(dists, axis=1)
    y_pred = np.array([classes[i] for i in pred_idx])
    return y_pred


def inductive_prototype_pipeline(X, y, n_shots=5, domain_label=""):
    """
    Orquestra Etapas 6-9 para um único domínio (ou para a base inteira, se
    chamado sem particionamento externo).

    Fluxo:
      1. Normalização robusta (Etapa 6) -- ajustada em TODO X do domínio,
         não só nos exemplos de calibração, pois PCA e K-Means (Etapas 7-8)
         são indutivos e não usam rótulo nenhum.
      2. PCA congelada (Etapa 7) sobre X normalizado inteiro.
      3. K-Means anônimo (Etapa 8) sobre os embeddings Z inteiros --
         SEM olhar y. (Guardado para uso futuro em confiança/rejeição;
         não participa da classificação por protótipo.)
      4. Seleção few-shot determinística dos exemplos de calibração.
      5. Protótipos (Etapa 9) calculados só com os exemplos de calibração.
      6. Classificação do restante por distância ao protótipo mais próximo.

    Retorna um dicionário com índices de teste, y_true, y_pred e os objetos
    ajustados (scaler, pca, kmeans) para inspeção posterior.
    """
    if len(np.unique(y)) < 2:
        print(f"   [AVISO {domain_label}] domínio com menos de 2 classes distintas -- pulando.")
        return None

    # Etapa 6: normalização robusta usa o domínio inteiro como "treino"
    # (não há separação treino/teste aqui -- é o espaço indutivo compartilhado)
    X_norm, _, scaler_stats = robust_normalization(X, X)

    # Etapa 7: PCA congelada sobre o domínio inteiro
    pca = fit_pca_encoder(X_norm, verbose_label=domain_label)
    Z = pca.transform(X_norm)

    # Etapa 8: K-Means anônimo, sem rótulos -- treinado aqui para existir
    # como estrutura (ex.: uso futuro em confiança/rejeição da Etapa 10),
    # mas NÃO é usado no argmin de classificação abaixo.
    kmeans = fit_anonymous_clusters(Z, verbose_label=domain_label)

    # Só a partir daqui os rótulos entram em jogo.
    train_index, test_index = get_few_shot_indices(y, n_shots, random_state=42)

    if len(test_index) == 0:
        print(f"   [AVISO {domain_label}] nenhuma amostra sobrou para avaliação "
              f"após separar {n_shots}-shot de calibração -- pulando.")
        return None

    Z_calib, y_calib = Z[train_index], y[train_index]
    Z_query, y_query = Z[test_index], y[test_index]

    # Etapa 9: protótipo médio + argmin de distância
    prototypes = compute_prototypes(Z_calib, y_calib)
    y_pred = classify_by_prototype(Z_query, prototypes)

    return {
        "test_index": test_index,
        "y_true": y_query,
        "y_pred": y_pred,
        "scaler_stats": scaler_stats,
        "pca": pca,
        "kmeans": kmeans,
        "prototypes": prototypes,
    }
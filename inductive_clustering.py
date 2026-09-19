import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

KMEANS_SEED = 20260722
KMEANS_N_CLUSTERS = 9
KMEANS_N_INIT = 100
PCA_N_COMPONENTS = 24


def robust_normalization(X_train, X_apply):
    q10 = np.percentile(X_train, 10, axis=0)
    q90 = np.percentile(X_train, 90, axis=0)
    mediana = np.median(X_train, axis=0)

    scale = q90 - q10
    scale[scale == 0] = 1.0 

    X_train_norm = (X_train - mediana) / scale
    X_apply_norm = (X_apply - mediana) / scale

    return X_train_norm, X_apply_norm, {"mediana": mediana, "scale": scale}


def fit_pca_encoder(X_norm, n_components=PCA_N_COMPONENTS, verbose_label=""):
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
    prototypes = {}
    for classe in np.unique(y_calib):
        mask = y_calib == classe
        prototypes[classe] = Z_calib[mask].mean(axis=0)
    return prototypes


def classify_by_prototype(Z_query, prototypes):
    classes = list(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in classes])

    dists = np.linalg.norm(
        Z_query[:, np.newaxis, :] - proto_matrix[np.newaxis, :, :], axis=2
    )

    pred_idx = np.argmin(dists, axis=1)
    y_pred = np.array([classes[i] for i in pred_idx])
    return y_pred


def inductive_prototype_pipeline(X, y, n_shots=5, domain_label=""):
    if len(np.unique(y)) < 2:
        print(f"   [AVISO {domain_label}] domínio com menos de 2 classes distintas -- pulando.")
        return None

    X_norm, _, scaler_stats = robust_normalization(X, X)

    pca = fit_pca_encoder(X_norm, verbose_label=domain_label)
    Z = pca.transform(X_norm)

    kmeans = fit_anonymous_clusters(Z, verbose_label=domain_label)

    train_index, test_index = get_few_shot_indices(y, n_shots, random_state=42)

    if len(test_index) == 0:
        print(f"   [AVISO {domain_label}] nenhuma amostra sobrou para avaliação "
              f"após separar {n_shots}-shot de calibração -- pulando.")
        return None

    Z_calib, y_calib = Z[train_index], y[train_index]
    Z_query, y_query = Z[test_index], y[test_index]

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
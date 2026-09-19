import numpy as np
from scipy.signal import welch


_trapz = getattr(np, "trapezoid", None) or np.trapz

SPECTRAL_BANDS_HZ = [
    (0.3, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 15.0),
    (15.0, 30.0),
    (30.0, 60.0),
]

HIGH_FREQ_BAND_INDICES = {3, 4, 5, 6}

QUANTILES = [10, 25, 50, 75, 90]


def _quantiles_across_links(values_per_link, quantiles=QUANTILES):
    return np.percentile(values_per_link, quantiles)


def extract_robust_statistics(matrix_2d):
    diff1 = np.diff(matrix_2d, n=1, axis=0)
    diff2 = np.diff(matrix_2d, n=2, axis=0)

    std_por_enlace = np.std(matrix_2d, axis=0)
    std_diff1_por_enlace = np.std(diff1, axis=0)
    std_diff2_por_enlace = np.std(diff2, axis=0)

    rms_diff1_por_enlace = np.sqrt(np.mean(diff1 ** 2, axis=0))
    rms_diff2_por_enlace = np.sqrt(np.mean(diff2 ** 2, axis=0))

    amplitude_total_por_enlace = np.max(matrix_2d, axis=0) - np.min(matrix_2d, axis=0)

    features = np.concatenate([
        _quantiles_across_links(std_por_enlace),
        _quantiles_across_links(std_diff1_por_enlace),
        _quantiles_across_links(std_diff2_por_enlace),
        [np.median(rms_diff1_por_enlace)],
        [np.median(rms_diff2_por_enlace)],
        [np.median(amplitude_total_por_enlace)],
        [np.percentile(amplitude_total_por_enlace, 10)],
        [np.percentile(amplitude_total_por_enlace, 90)],
    ])

    names = (
        [f"stat_std_q{q}" for q in QUANTILES]
        + [f"stat_std_diff1_q{q}" for q in QUANTILES]
        + [f"stat_std_diff2_q{q}" for q in QUANTILES]
        + ["stat_rms_diff1_median", "stat_rms_diff2_median", "stat_amplitude_total_median",
           "stat_amplitude_total_q10", "stat_amplitude_total_q90"]
    )

    assert len(features) == 20, f"esperado 20 features, obtido {len(features)}"
    return features, names

def _welch_psd(signal_1d, fs):
    T = len(signal_1d)
    nperseg = min(512, T)
    noverlap = max(min(256, T // 2 - 1), 0)
    return welch(signal_1d, fs=fs, nperseg=nperseg, noverlap=noverlap)


def _band_power_from_psd(freqs, psd, band_low, band_high):
    mask = (freqs >= band_low) & (freqs < band_high)
    if not np.any(mask):
        return 0.0
    return _trapz(psd[mask], freqs[mask])


def extract_global_spectrum(psd_por_enlace):
    n_enlaces = len(psd_por_enlace)
    band_power_por_enlace = np.zeros((n_enlaces, len(SPECTRAL_BANDS_HZ)))
    energia_total_por_enlace = np.zeros(n_enlaces)

    for enlace, (freqs, psd) in enumerate(psd_por_enlace):
        energia_total_por_enlace[enlace] = _trapz(psd, freqs)
        for banda_idx, (low, high) in enumerate(SPECTRAL_BANDS_HZ):
            band_power_por_enlace[enlace, banda_idx] = _band_power_from_psd(freqs, psd, low, high)

    features_bandas = []
    names = []
    for banda_idx, (low, high) in enumerate(SPECTRAL_BANDS_HZ):
        quantis = _quantiles_across_links(band_power_por_enlace[:, banda_idx])
        features_bandas.append(quantis)
        names.extend([f"spec_band_{low}_{high}Hz_q{q}" for q in QUANTILES])

    energia_ordenada = np.sort(energia_total_por_enlace)
    names.extend([f"spec_energia_total_ordenada_{i}" for i in range(n_enlaces)])

    features = np.concatenate(features_bandas + [energia_ordenada])

    assert len(features) == 44, f"esperado 44 features, obtido {len(features)}"
    return features, names


def _spectral_entropy(psd):
    psd_norm = psd / (np.sum(psd) + 1e-12)
    psd_norm = psd_norm[psd_norm > 0]  # evita log(0)
    return -np.sum(psd_norm * np.log2(psd_norm))


SUMMARY_STATS = ["q10", "q25", "q50", "q75", "q90", "mean", "min", "max"]
SUMMARY_STATS_WITH_STD = SUMMARY_STATS + ["std"]


def _summarize_across_links(values_per_link, include_std=False):
    quantis = _quantiles_across_links(values_per_link)
    base = np.concatenate([
        quantis,
        [np.mean(values_per_link), np.min(values_per_link), np.max(values_per_link)],
    ])
    if include_std:
        return np.concatenate([base, [np.std(values_per_link)]])
    return base


def extract_spectral_shape(psd_por_enlace):
    n_enlaces = len(psd_por_enlace)
    n_bandas = len(SPECTRAL_BANDS_HZ)

    proporcao_por_banda_por_enlace = np.zeros((n_enlaces, n_bandas))
    entropia_por_enlace = np.zeros(n_enlaces)

    for enlace, (freqs, psd) in enumerate(psd_por_enlace):
        energia_total = _trapz(psd, freqs) + 1e-12

        for banda_idx, (low, high) in enumerate(SPECTRAL_BANDS_HZ):
            energia_banda = _band_power_from_psd(freqs, psd, low, high)
            proporcao_por_banda_por_enlace[enlace, banda_idx] = energia_banda / energia_total

        entropia_por_enlace[enlace] = _spectral_entropy(psd)

    blocos = []
    names = []

    for banda_idx, (low, high) in enumerate(SPECTRAL_BANDS_HZ):
        is_high_freq = banda_idx in HIGH_FREQ_BAND_INDICES
        resumo = _summarize_across_links(
            proporcao_por_banda_por_enlace[:, banda_idx], include_std=is_high_freq
        )
        blocos.append(resumo)
        stats_labels = SUMMARY_STATS_WITH_STD if is_high_freq else SUMMARY_STATS
        names.extend([f"shape_prop_band_{low}_{high}Hz_{stat}" for stat in stats_labels])

    resumo_entropia = _summarize_across_links(entropia_por_enlace, include_std=False)
    blocos.append(resumo_entropia)
    names.extend([f"shape_entropy_{stat}" for stat in SUMMARY_STATS])

    features = np.concatenate(blocos)

    assert len(features) == 68, f"esperado 68 features, obtido {len(features)}"
    return features, names

N_SEGMENTOS_TEMPORAIS = 12
QUANTILES_TEMPORAIS = [25, 50, 75]


def extract_temporal_evolution(matrix_2d):
    T, n_enlaces = matrix_2d.shape

    energia_media_por_amostra = np.mean(matrix_2d ** 2, axis=0)
    energia_media_por_amostra = np.where(
        energia_media_por_amostra == 0, 1.0, energia_media_por_amostra
    )

    limites_segmentos = np.linspace(0, T, N_SEGMENTOS_TEMPORAIS + 1).astype(int)

    blocos = []
    names = []
    for seg_idx in range(N_SEGMENTOS_TEMPORAIS):
        inicio, fim = limites_segmentos[seg_idx], limites_segmentos[seg_idx + 1]
        trecho = matrix_2d[inicio:fim]

        if trecho.shape[0] == 0:
            energia_normalizada_por_enlace = np.zeros(n_enlaces)
        else:
            energia_segmento = np.mean(trecho ** 2, axis=0)
            energia_normalizada_por_enlace = energia_segmento / energia_media_por_amostra

        quantis = _quantiles_across_links(energia_normalizada_por_enlace, QUANTILES_TEMPORAIS)
        blocos.append(quantis)
        names.extend([f"temporal_seg{seg_idx}_energia_q{q}" for q in QUANTILES_TEMPORAIS])

    features = np.concatenate(blocos)

    assert len(features) == 36, f"esperado 36 features, obtido {len(features)}"
    return features, names


def extract_spatial_correlation(matrix_2d):
    with np.errstate(invalid="ignore", divide="ignore"):
        matriz_correlacao = np.corrcoef(matrix_2d, rowvar=False)
    matriz_correlacao = np.nan_to_num(matriz_correlacao, nan=0.0)

    autovalores = np.linalg.eigvalsh(matriz_correlacao) 
    autovalores = autovalores[::-1]

    soma = np.sum(autovalores)
    autovalores_normalizados = autovalores / soma if soma != 0 else autovalores

    names = [f"spatial_corr_eigval_{i}" for i in range(len(autovalores_normalizados))]

    assert len(autovalores_normalizados) == 9, (
        f"esperado 9 autovalores, obtido {len(autovalores_normalizados)}"
    )
    return autovalores_normalizados, names


def extract_signal_features(matrix_2d, fs):
    n_enlaces = matrix_2d.shape[1]
    psd_por_enlace = [_welch_psd(matrix_2d[:, enlace], fs) for enlace in range(n_enlaces)]

    feats_stat, names_stat = extract_robust_statistics(matrix_2d)
    feats_spec, names_spec = extract_global_spectrum(psd_por_enlace)
    feats_shape, names_shape = extract_spectral_shape(psd_por_enlace)
    feats_temporal, names_temporal = extract_temporal_evolution(matrix_2d)
    feats_spatial, names_spatial = extract_spatial_correlation(matrix_2d)

    features = np.concatenate([
        feats_stat, feats_spec, feats_shape, feats_temporal, feats_spatial
    ])
    names = names_stat + names_spec + names_shape + names_temporal + names_spatial

    assert len(features) == 177, f"esperado 177 features por ramo, obtido {len(features)}"
    return features, names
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

HIGH_FREQ_BAND_INDICES = {3, 4, 5, 6}  # 4-8, 8-15, 15-30, 30-60 Hz

QUANTILES = [10, 25, 50, 75, 90]


def _quantiles_across_links(values_per_link, quantiles=QUANTILES):
    return np.percentile(values_per_link, quantiles)


# ==============================================================================
# BLOCO 1 -- ESTATÍSTICAS ROBUSTAS (relatório: 20 -- aqui: 20, fechado)
# ==============================================================================
def extract_robust_statistics(matrix_2d):
    diff1 = np.diff(matrix_2d, n=1, axis=0)  # (T-1, 9)
    diff2 = np.diff(matrix_2d, n=2, axis=0)  # (T-2, 9)

    std_por_enlace = np.std(matrix_2d, axis=0)          # (9,)
    std_diff1_por_enlace = np.std(diff1, axis=0)        # (9,)
    std_diff2_por_enlace = np.std(diff2, axis=0)        # (9,)

    rms_diff1_por_enlace = np.sqrt(np.mean(diff1 ** 2, axis=0))  # (9,)
    rms_diff2_por_enlace = np.sqrt(np.mean(diff2 ** 2, axis=0))  # (9,)

    amplitude_total_por_enlace = np.max(matrix_2d, axis=0) - np.min(matrix_2d, axis=0)  # (9,)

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


# ==============================================================================
# BLOCO 2 -- ESPECTRO GLOBAL (relatório: 44 -- aqui: 44, fechado)
# ==============================================================================
def _welch_psd(signal_1d, fs):
    T = len(signal_1d)
    nperseg = min(512, T)
    noverlap = max(min(256, T // 2 - 1), 0)
    return welch(signal_1d, fs=fs, nperseg=nperseg, noverlap=noverlap)


def _band_power_from_psd(freqs, psd, band_low, band_high):
    """P_b(j) = integral de f_low a f_high de S_j(f) df, a partir de uma PSD já calculada."""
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


# ==============================================================================
# BLOCO 3 -- FORMA ESPECTRAL (relatório: 68 -- aqui: 68, fechado)
# ==============================================================================
def _spectral_entropy(psd):
    """Entropia de Shannon da PSD normalizada (probabilidade por bin de frequência)."""
    psd_norm = psd / (np.sum(psd) + 1e-12)
    psd_norm = psd_norm[psd_norm > 0]  # evita log(0)
    return -np.sum(psd_norm * np.log2(psd_norm))


SUMMARY_STATS = ["q10", "q25", "q50", "q75", "q90", "mean", "min", "max"]
SUMMARY_STATS_WITH_STD = SUMMARY_STATS + ["std"]


def _summarize_across_links(values_per_link, include_std=False):
    """
    8 estatísticas de resumo entre enlaces: quantis 10/25/50/75/90% +
    média + min + max. Se include_std=True, adiciona desvio-padrão como
    9ª estatística (decisão (2) do docstring do topo, aplicada só às 4
    bandas de frequência mais alta).
    """
    quantis = _quantiles_across_links(values_per_link)
    base = np.concatenate([
        quantis,
        [np.mean(values_per_link), np.min(values_per_link), np.max(values_per_link)],
    ])
    if include_std:
        return np.concatenate([base, [np.std(values_per_link)]])
    return base


def extract_spectral_shape(psd_por_enlace):
    """
    psd_por_enlace: lista de 9 tuplas (freqs, psd), uma por enlace,
                    já calculadas por _welch_psd (evita recomputar a FFT
                    pela terceira vez -- a primeira é no filtro, a segunda
                    seria aqui, se não reaproveitássemos do bloco anterior).

    Decomposição usada (68 features, FECHADA por decisão do autor -- ver
    nota do topo, item 2):
      - 3 bandas de frequência baixa (0.3-1, 1-2, 2-4 Hz) + entropia espectral:
        8 estatísticas cada (quantis 10/25/50/75/90% + média + mín + máx)  -> 4 x 8 = 32
      - 4 bandas de frequência alta (4-8, 8-15, 15-30, 30-60 Hz):
        9 estatísticas cada (as 8 acima + desvio-padrão entre enlaces)    -> 4 x 9 = 36
      TOTAL: 32 + 36 = 68
    """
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

    # Entropia espectral permanece com as 8 estatísticas originais (não é
    # uma "banda de frequência alta" -- ver decisão (2) do docstring do topo).
    resumo_entropia = _summarize_across_links(entropia_por_enlace, include_std=False)
    blocos.append(resumo_entropia)
    names.extend([f"shape_entropy_{stat}" for stat in SUMMARY_STATS])

    features = np.concatenate(blocos)

    assert len(features) == 68, f"esperado 68 features, obtido {len(features)}"
    return features, names


# ==============================================================================
# BLOCO 4 -- EVOLUÇÃO TEMPORAL (relatório: 36 -- aqui: 36, fechado)
# ==============================================================================
N_SEGMENTOS_TEMPORAIS = 12
QUANTILES_TEMPORAIS = [25, 50, 75]


def extract_temporal_evolution(matrix_2d):
    """
    matrix_2d: (Tempo, 9) -- A_filt ou D_filt, já filtrado e agregado.

    Descrição do relatório (Etapa 5): "energia dos nove enlaces em 12
    segmentos, normalizada pela média; quantis 25/50/75%".

    Decomposição usada (36 features, fechada com confiança -- a fórmula
    não deixa outra leitura possível):
      1. Divide a gravação em 12 segmentos temporais contíguos (o último
         segmento absorve o resto quando T não é múltiplo de 12).
      2. Para cada segmento e cada um dos 9 enlaces, calcula a energia
         (soma dos quadrados) do trecho, normalizada pela energia média
         por amostra do enlace inteiro (T amostras) -- essa normalização
         é o que torna os 12 números de um enlace comparáveis entre si
         independente da duração/energia total daquela gravação.
      3. Para cada um dos 12 segmentos, resume os 9 valores de energia
         normalizada (um por enlace) nos quantis 25/50/75% entre enlaces.
      TOTAL: 12 segmentos x 3 quantis = 36
    """
    T, n_enlaces = matrix_2d.shape

    # Energia média por amostra de cada enlace, ao longo da gravação inteira,
    # usada como referência de normalização (evita que um enlace com sinal
    # naturalmente mais forte domine a comparação entre segmentos).
    energia_media_por_amostra = np.mean(matrix_2d ** 2, axis=0)  # (9,)
    energia_media_por_amostra = np.where(
        energia_media_por_amostra == 0, 1.0, energia_media_por_amostra
    )  # evita divisão por zero em enlaces degenerados

    limites_segmentos = np.linspace(0, T, N_SEGMENTOS_TEMPORAIS + 1).astype(int)

    blocos = []
    names = []
    for seg_idx in range(N_SEGMENTOS_TEMPORAIS):
        inicio, fim = limites_segmentos[seg_idx], limites_segmentos[seg_idx + 1]
        trecho = matrix_2d[inicio:fim]  # (tamanho_do_segmento, 9)

        if trecho.shape[0] == 0:
            # Segmento vazio só pode ocorrer em gravações com menos amostras
            # que segmentos (T < 12), fora do esperado pela Etapa 1 (mínimo
            # de 256 pacotes) -- tratado aqui só para não quebrar o pipeline.
            energia_normalizada_por_enlace = np.zeros(n_enlaces)
        else:
            energia_segmento = np.mean(trecho ** 2, axis=0)  # (9,) energia por amostra do segmento
            energia_normalizada_por_enlace = energia_segmento / energia_media_por_amostra

        quantis = _quantiles_across_links(energia_normalizada_por_enlace, QUANTILES_TEMPORAIS)
        blocos.append(quantis)
        names.extend([f"temporal_seg{seg_idx}_energia_q{q}" for q in QUANTILES_TEMPORAIS])

    features = np.concatenate(blocos)

    assert len(features) == 36, f"esperado 36 features, obtido {len(features)}"
    return features, names


# ==============================================================================
# BLOCO 5 -- CORRELAÇÃO ESPACIAL (relatório: 9 -- aqui: 9, fechado)
# ==============================================================================
def extract_spatial_correlation(matrix_2d):
    """
    matrix_2d: (Tempo, 9) -- A_filt ou D_filt, já filtrado e agregado.

    Descrição do relatório (Etapa 5): "autovalores normalizados da matriz
    de correlação 9 x 9 dos enlaces".

    Decomposição usada (9 features, fechada com confiança -- a matriz de
    correlação entre 9 enlaces tem exatamente 9 autovalores, não há
    decisão de decomposição a fazer):
      1. Matriz de correlação de Pearson 9x9 entre os enlaces (cada enlace
         é uma série temporal de T amostras).
      2. Autovalores dessa matriz simétrica (reais, via eigh), ordenados
         do maior para o menor.
      3. Normalizados pela soma (que é sempre 9, o traço de uma matriz de
         correlação), para que representem a fração de variância conjunta
         explicada por cada componente -- interpretação de "quanto os
         enlaces se movem juntos" mencionada no relatório.
      TOTAL: 9
    """
    # rowvar=False: cada coluna (enlace) é uma variável, cada linha uma amostra no tempo.
    # Um enlace constante (desvio-padrão zero) produz divisão 0/0 dentro do
    # corrcoef -- o RuntimeWarning correspondente é esperado e tratado logo
    # abaixo pelo nan_to_num, por isso é suprimido aqui em vez de printado.
    with np.errstate(invalid="ignore", divide="ignore"):
        matriz_correlacao = np.corrcoef(matrix_2d, rowvar=False)  # (9, 9)
    matriz_correlacao = np.nan_to_num(matriz_correlacao, nan=0.0)  # enlace constante -> corr indefinida

    autovalores = np.linalg.eigvalsh(matriz_correlacao)  # reais, ordem crescente
    autovalores = autovalores[::-1]  # maior para o menor

    soma = np.sum(autovalores)
    autovalores_normalizados = autovalores / soma if soma != 0 else autovalores

    names = [f"spatial_corr_eigval_{i}" for i in range(len(autovalores_normalizados))]

    assert len(autovalores_normalizados) == 9, (
        f"esperado 9 autovalores, obtido {len(autovalores_normalizados)}"
    )
    return autovalores_normalizados, names


# ==============================================================================
# ORQUESTRADOR -- usado igualmente para o ramo de amplitude (A_filt) e de
# fase (D_filt), pois a matemática dos cinco blocos independe de qual
# grandeza física está sendo resumida.
# ==============================================================================
def extract_signal_features(matrix_2d, fs):
    """
    matrix_2d: (Tempo, 9) -- A_filt ou D_filt
    fs: frequência de amostragem da gravação (Hz) = T / duração_segundos

    Retorna (vetor_de_features, nomes_das_features).
    Total: 20 + 44 + 68 + 36 + 9 = 177 por ramo.

    A PSD de Welch é calculada UMA VEZ por enlace aqui e reaproveitada pelos
    dois blocos espectrais (extract_global_spectrum e extract_spectral_shape),
    em vez de cada bloco recalcular a FFT por conta própria -- evita repetir
    o trabalho mais caro da extração 2x por gravação x ramo x enlace.
    """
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np

from extract_signal_features import extract_signal_features
from generate_metadata import generate_metadata
from generate_results import generate_results
from load_csi_matrices import load_csi_matrix
from parse_arguments import parse_arguments
from process_labels import process_labels

from constants import CSV_PATH, CSI_BASE_DIR, SHOTS_LIST
from feature_cache import load_feature_cache, save_feature_cache
from domain_pipeline import run_pipeline_per_domain

from linear_detrending import linear_detrending
from apply_imputation import apply_imputation
from log_compression import log_compression
from mad_clipping import mad_clipping

from adjacent_subcarrier_ratio import adjacent_subcarrier_ratio
from calculate_phase_distance import calculate_phase_distance
from remove_packet_rotation import remove_packet_rotation
from project_unit_circle import project_unit_circle

from apply_filter_and_aggregate import apply_filter_and_aggregate


def process_single_file(args):
    idx_df, label, base_dir = args
    
    H = load_csi_matrix(label, base_dir)
    if H is None: return None

    fs = H.shape[0] / 3.0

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
    D = D.reshape(D.shape[0], 9, 30)
    D_filt = apply_filter_and_aggregate(D)
    
    features_amplitude, _ = extract_signal_features(A_filt, fs)
    features_fase, _ = extract_signal_features(D_filt, fs)

    features_combinadas = np.concatenate([features_amplitude, features_fase])

    return (idx_df, features_combinadas)


def main():
    args = parse_arguments()
    df = process_labels(CSV_PATH, limit=args.limit)

    cached = load_feature_cache(limit=args.limit)

    if cached is not None: X, valid_indices = cached
    else:
        X = []
        valid_indices = []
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

        if not args.limit: save_feature_cache(X, valid_indices)

    df_valid = df.loc[valid_indices].copy()
    for n_shots in SHOTS_LIST:
        df_test = run_pipeline_per_domain(X, df_valid, n_shots=n_shots)

        metadata, results_dir = generate_metadata()
        results_dir = f"{results_dir}_{n_shots}shot"
        metadata["n_shots"] = n_shots
        generate_results(df_test, metadata, results_dir)


if __name__ == "__main__":
    main()
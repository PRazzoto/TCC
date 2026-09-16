# load_csi_matrices.py
import scipy.io as sio
import numpy as np
import os

# Etapa 1 do relatório: "O extrator rejeita entradas com menos de 256
# pacotes." T é o número de pacotes (primeiro eixo de H, após empilhar).
MIN_PACOTES = 256


def load_csi_matrix(label_name, base_dir):
    file_path = os.path.join(base_dir, f"{label_name}.mat")
    
    if not os.path.exists(file_path):
        return None 
        
    try:
        mat = sio.loadmat(file_path)
        traces = mat["trace"]
        
        csi_stack = []
        for pacote in traces.flatten():
            csi_complex = pacote['csi']
            if csi_complex.size == 0:
                continue
            
            # Pega o tensor do pacote (ex: 3x3x30 ou 1x3x30)
            matriz_real_complexa = csi_complex.flatten()[0]
            
            # NÃO ACHATAR e NÃO usar np.abs aqui. Guardamos a matriz complexa original
            csi_stack.append(matriz_real_complexa)
            
        if len(csi_stack) == 0:
            return None 
            
        # Garante que todos os pacotes têm o mesmo shape antes de empilhar
        expected_shape = csi_stack[0].shape
        csi_stack_valid = [p for p in csi_stack if p.shape == expected_shape]
        
        # Cria o tensor H final: Dimensão esperada (T, N_tx, N_rx, 30)
        # Sendo T = tempo (pacotes), e 30 = subportadoras (último eixo)
        H = np.array(csi_stack_valid, dtype=np.complex128) 

        # Etapa 1 do relatório: rejeita gravações com T < 256 pacotes.
        # Sem este corte, gravações anormalmente curtas distorcem fs=T/3
        # e todos os filtros/janelas que dependem dela rio abaixo.
        if H.shape[0] < MIN_PACOTES:
            return None

        return H
        
    except Exception as e:
        print(f"\n[ERRO no arquivo {label_name}]: {type(e).__name__} - {e}")
        return None

def load_csi_matrices(df, base_dir):
    print("1. Extraindo todos os arquivos CSI Complexos para a memória...")
    raw_matrices = []
    valid_indices = []
    total = len(df)
    
    for idx, (idx_df, row) in enumerate(df.iterrows()):
        print(f"Carregando arquivo .mat: {idx+1}/{total}", end="\r")
        H = load_csi_matrix(row['label'], base_dir)
        
        if H is not None:
            raw_matrices.append(H)
            valid_indices.append(idx_df)
            
    print() 
    return raw_matrices, df.loc[valid_indices].copy()
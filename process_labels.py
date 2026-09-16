import pandas as pd

ATIVIDADES_ESPERADAS = {'nothing', 'walk', 'rotation', 'jump', 'wave', 'lie_down', 'pick_up', 'sit_down', 'stand_up'}
ACTIVITY_COLS = ['user_1_activity', 'user_2_activity', 'user_3_activity','user_4_activity', 'user_5_activity', 'user_6_activity']


def _activities_present(row):
    return [
        str(row[col]).strip() for col in ACTIVITY_COLS
        if pd.notna(row[col]) and str(row[col]).strip() != ''
    ]


def _unanimous_activity_or_none(row):
    atividades_preenchidas = _activities_present(row)

    if len(atividades_preenchidas) == 0:
        return None

    if len(set(atividades_preenchidas)) == 1:
        return atividades_preenchidas[0]

    return None


def _avisar_rotulos_inesperados(df):
    rotulos_inesperados = set(df['collective_activity'].unique()) - ATIVIDADES_ESPERADAS
    if rotulos_inesperados:
        print(f"   [AVISO] rótulos fora das 9 atividades esperadas do relatório: "
              f"{sorted(rotulos_inesperados)} -- confira o CSV.")

def process_labels_holdout(csv_path, limit=None):
    print("1. Processando CSV e gerando rótulos (holdout, 2/4/5 usuários, unânimes)...")
    df = pd.read_csv(csv_path)

    df = df[df['number_of_users'].isin([2, 4, 5])].copy()

    df['collective_activity'] = df.apply(_unanimous_activity_or_none, axis=1)

    n_divergentes = df['collective_activity'].isna().sum()
    if n_divergentes > 0:
        print(f"   -> {n_divergentes} gravações multiusuário com atividades divergentes "
              f"-- excluídas (regra de unanimidade do experimento original).")
    df = df.dropna(subset=['collective_activity']).copy()

    if limit is not None:
        df = df.head(limit)

    _avisar_rotulos_inesperados(df)

    print(f"   -> {len(df)} gravações de holdout (2/4/5 usuários, unânimes), "
          f"{df['collective_activity'].nunique()} classes distintas.")

    return df
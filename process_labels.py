import pandas as pd

ACTIVITY_COLS = ['user_1_activity', 'user_2_activity', 'user_3_activity','user_4_activity', 'user_5_activity', 'user_6_activity']


def _activities_present(row):
    return [
        str(row[col]).strip() for col in ACTIVITY_COLS
        if pd.notna(row[col]) and str(row[col]).strip() != ''
    ]


def _unanimous_activity_or_none(row):
    atividades_preenchidas = _activities_present(row)
    if len(atividades_preenchidas) == 0: return None
    if len(set(atividades_preenchidas)) == 1: return atividades_preenchidas[0]
    return None


def process_labels(csv_path, limit=None):
    df = pd.read_csv(csv_path)

    df = df[df['number_of_users'].isin([2, 4, 5])].copy()
    df['collective_activity'] = df.apply(_unanimous_activity_or_none, axis=1)
    df = df.dropna(subset=['collective_activity']).copy()

    if limit is not None: df = df.head(limit)

    return df
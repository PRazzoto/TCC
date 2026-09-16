import os
import json
import matplotlib.pyplot as plt
import seaborn as sns

def generate_results(df_test, metadata, results_dir):
    print("4. Gerando e Salvando Dashboard...")
    os.makedirs(results_dir, exist_ok=True)
    
    acc_geral = df_test['correct'].mean() * 100
    metadata["acuracia_global"] = f"{acc_geral:.2f}%"
    
    print("\n" + "="*40)
    print(f"--- RESULTADOS SALVOS EM: {results_dir} ---")
    print(f"Acurácia Global: {acc_geral:.2f}%")
    print("="*40)
    
    report_path = os.path.join(results_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    # 'Acurácia por Quantidade de Usuários' estava removido daqui porque o
    # pipeline antigo era restrito a number_of_users == 1 (sempre uma única
    # barra, sem informação). Agora que df_test vem de process_labels_holdout
    # (2, 4 ou 5 usuários simultâneos por gravação), a coluna volta a variar
    # de verdade -- e o relatório trata isso como resultado de interesse
    # próprio (seção 6, "Auditoria balanceada de quantidade de usuários":
    # diferenças medianas de recuperação entre 4-2, 5-2, 5-4 usuários). Por
    # isso o painel volta, ao lado de ambiente, banda e atividade.
    acc_by_users = df_test.groupby('number_of_users')['correct'].mean() * 100
    acc_by_environment = df_test.groupby('environment')['correct'].mean() * 100
    acc_by_band = df_test.groupby('wifi_band')['correct'].mean() * 100
    acc_by_activity = (df_test.groupby('collective_activity')['correct'].mean() * 100).sort_values()

    sns.set_theme(style="whitegrid")
    # Layout 2x2 no lado esquerdo (usuários, ambiente, banda) + um painel
    # alto e estreito à direita para atividade (9 barras horizontais
    # precisam de mais altura que os outros três, que têm poucas categorias).
    fig = plt.figure(figsize=(19, 10))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.1])
    ax_users = fig.add_subplot(gs[0, 0])
    ax_environment = fig.add_subplot(gs[1, 0])
    ax_band = fig.add_subplot(gs[2, 0])
    ax_activity = fig.add_subplot(gs[:, 1])

    fig.suptitle(f'Resultados (Encoder Indutivo + Protótipo) | Acurácia: {acc_geral:.2f}%', fontsize=16)

    sns.barplot(x=acc_by_users.index.astype(str), y=acc_by_users.values, ax=ax_users,
                hue=acc_by_users.index.astype(str), palette="Purples_d", legend=False)
    ax_users.set_title('Acurácia por Quantidade de Usuários')
    ax_users.set_xlabel('Nº de Usuários')
    ax_users.set_ylabel('Acurácia (%)')
    ax_users.set_ylim(0, 100)
    ax_users.axhline(100/9, color='gray', linestyle='--', linewidth=1)

    sns.barplot(x=acc_by_environment.index, y=acc_by_environment.values, ax=ax_environment,
                hue=acc_by_environment.index, palette="Blues_d", legend=False)
    ax_environment.set_title('Acurácia por Ambiente')
    ax_environment.set_xlabel('Ambiente')
    ax_environment.set_ylabel('Acurácia (%)')
    ax_environment.set_ylim(0, 100)

    sns.barplot(x=acc_by_band.index, y=acc_by_band.values, ax=ax_band,
                hue=acc_by_band.index, palette="Greens_d", legend=False)
    ax_band.set_title('Acurácia por Banda Wi-Fi')
    ax_band.set_xlabel('Banda Wi-Fi (GHz)')
    ax_band.set_ylabel('Acurácia (%)')
    ax_band.set_ylim(0, 100)

    sns.barplot(x=acc_by_activity.values, y=acc_by_activity.index, ax=ax_activity,
                hue=acc_by_activity.index, palette="Oranges_d", legend=False, orient='h')
    ax_activity.set_title('Acurácia por Atividade (9 classes)')
    ax_activity.set_xlabel('Acurácia (%)')
    ax_activity.set_ylabel('')
    ax_activity.set_xlim(0, 100)
    ax_activity.axvline(100/9, color='gray', linestyle='--', linewidth=1, label='Acaso (1/9)')
    ax_activity.legend(loc='lower right', fontsize=8)

    plt.tight_layout()

    plot_path = os.path.join(results_dir, "dashboard.png")
    plt.savefig(plot_path, dpi=300)

    plt.show()
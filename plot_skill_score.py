'''
Descrizione:

'''

import sys
import logging
import warnings
import matplotlib.pyplot as plt
import random
import pandas as pd
import numpy as np
import time
import os

sys.path.append('.')
os.chdir('/home/daniele/Ricerche/PhD_Genova')
# os.chdir('/project/meteo/DanieleC')
from le_mie_funzioni.f_errori import F_skill_score_mirror
from le_mie_funzioni.f_errori import ss_positivo

seed = 777
random.seed(seed)

plt.rc('font', family='Helvetica', weight='normal', size=8)

warnings.filterwarnings('ignore')

level = logging.WARNING
formato = '[%(levelname)s] %(asctime)s - %(message)s'
logging.basicConfig(level=level, format=formato, datefmt='%Y-%m-%d %H:%M:%S', force=True)

os.chdir('/home/daniele/Ricerche/PhD_Genova')
work_dir = os.getcwd()
HD_dir = '/media/daniele/Moria'

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

def plot_skill_score_ordinati(df_errori_prev, df_errori_ref, stazioni, indici_ss, nome_prev='prev', nome_ref='era5', titolo='titolo', cartella_salvataggio=None, pop_up_plot=False):
    '''
    Le stazioni vengono ordinate, sull'asse x, in base alla somma degli ss. Quelle più a sinistra sono quelle che hanno gli ss maggiori.
    '''

    ss = pd.DataFrame(np.nan, index=[f'SS_{x}' for x in indici_ss], columns=stazioni)

    errori_prev = df_errori_prev[[x for x in df_errori_prev.columns if nome_prev in x]]
    errori_prev.columns = [x.split('_')[0] for x in errori_prev.columns]

    errori_ref = df_errori_ref[[x for x in df_errori_ref.columns if nome_ref in x]]
    errori_ref.columns = [x.split('_')[0] for x in errori_ref.columns]

    for s in stazioni:
        for i in indici_ss:
            if 'Pearson' in i: ss.loc[f'SS_{i}', s] = F_skill_score_mirror(errori_prev.loc[i, s], errori_ref.loc[i, s], 1)
            else: ss.loc[f'SS_{i}', s] = F_skill_score_mirror(errori_prev.loc[i, s], errori_ref.loc[i, s], 0)

    ss = ss * 100
    # Ordino
    ss.loc['somma'] = ss.sum()
    ss = ss.sort_values(by=['somma'], axis=1, ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i in indici_ss:
        a = ss.loc[f'SS_{i}']
        media_negativa = np.round(np.mean(a[a<0]),2)
        if np.isnan(media_negativa): media_negativa = 0
        label = f"SS {i} total mean: {np.round(np.mean(a),2)}%, positive mean: {np.round(np.mean(a[a>0]),2)}%, negative mean: {media_negativa}%, positive: {np.round(ss_positivo(ss.loc[f'SS_{i}']),3)}%"

        ax.plot(ss.loc[f'SS_{i}'], marker='o', markersize=2, lw=1, label=label)

    stazioni = ss.columns.tolist() # !!!
    ax.set_xticks(range(ss.shape[1]), stazioni)
    # ax.tick_params(axis='x', labelsize=6, width=1, length=3, labelbottom=True, labelrotation=60)
    ax.tick_params(axis='x', labelsize=4, width=1, length=3, labelbottom=True, labelrotation=60)
    ax.legend(prop={'size': 7}, loc=3)
    plt.title(titolo, fontsize=8)
    ax.margins(0.02)
    ax.axhline(y=0, color='black', lw=1.5, ls='--', alpha=0.75, zorder=-1)
    ax.set_ylim([-50, 50])
    ax.set_ylabel('Skill Score [%]')
    ax.grid(alpha=0.3)
    if cartella_salvataggio: plt.savefig(f"{cartella_salvataggio}/{titolo.replace(' ', '_')}.png", dpi=300, format='png', bbox_inches='tight')
    if pop_up_plot: plt.show()
    plt.close()
    
    return ss

#%%
identificativo = 1690365029
indici_SS = ['NMAE', 'NRMSE', 'Pearson']
data_dir = f'{work_dir}/Kfold_vento_Italia/run_{identificativo}'
lista_df_errori = sorted([x for x  in os.listdir(data_dir) if 'df_errori_kfold_' in x])

df_errori_tot = pd.DataFrame()
for i in lista_df_errori:
    df = pd.read_csv(f'{data_dir}/{i}', index_col=0)
    df_errori_tot = pd.concat([df_errori_tot, df], axis=1)

df_errori_prev = df_errori_tot[[x for x in df_errori_tot.columns if 'prev' in x]]
df_errori_ref = df_errori_tot[[x for x in df_errori_tot.columns if 'era5' in x]]
stazioni = [str(x.split('_')[0]) for x in df_errori_prev.columns.tolist()]

plot_skill_score_ordinati(df_errori_prev, df_errori_ref, stazioni, indici_SS, nome_prev='prev', nome_ref='era5', titolo=f'Skill Score {len(lista_df_errori)}-fold', cartella_salvataggio=data_dir, pop_up_plot=True)

###

for ind, df in enumerate(lista_df_errori):
    df = pd.read_csv(f'{data_dir}/{df}', index_col=0)
    
    df_errori_prev = df[[x for x in df.columns if 'prev' in x]]
    df_errori_ref = df[[x for x in df.columns if 'era5' in x]]
    stazioni = [str(x.split('_')[0]) for x in df.columns.tolist()]
    
    plot_skill_score_ordinati(df_errori_prev, df_errori_ref, stazioni, indici_SS, nome_prev='prev', nome_ref='era5', titolo=f'Skill Score {len(lista_df_errori)}-fold - fold {ind+1}', cartella_salvataggio=data_dir, pop_up_plot=True)

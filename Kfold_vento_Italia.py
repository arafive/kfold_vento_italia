'''
Descrizione:

'''

import sys
import logging
import warnings
import random
import pandas as pd
import numpy as np
import time
import os
from tabulate import tabulate

from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import PReLU

seed = 777
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
tf.keras.utils.set_random_seed(seed)
tf.config.experimental.enable_op_determinism()
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['PYTHONHASHSEED'] = str(seed)

sys.path.append('.')
os.chdir('/home/daniele/Ricerche/PhD_Genova')
# os.chdir('/project/meteo/DanieleC')
from le_mie_funzioni.f_errori import F_indici_errori_deterministici
from le_mie_funzioni.f_errori import F_indici_errori_deterministici_temperatura
from le_mie_funzioni.f_errori import F_skill_score_mirror

warnings.filterwarnings('ignore')

level = logging.WARNING
formato = '[%(levelname)s] %(asctime)s - %(message)s'
logging.basicConfig(level=level, format=formato, datefmt='%Y-%m-%d %H:%M:%S', force=True)

# os.chdir('/project/meteo/DanieleC')
work_dir = os.getcwd()
HD_dir = work_dir

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

def model_regr(shape_in):

    x_in = Input(shape_in)
    x = Dropout(0.15)(x_in)
    x1 = Dense(shape_in*3,activation = 'relu',kernel_regularizer = 'l2')(x)
    x = Dropout(0.5)(x1)
    x = Dense(shape_in*4,activation = 'relu')(x)
    x = Dropout(0.65)(x)
    x = Dense(shape_in*4,activation = 'relu')(x)
    x = Dropout(0.65)(x)
    x2 = Dense(shape_in*3,activation = 'relu')(x)

    xadd = Add()([x1,x2])
    xadd = PReLU()(xadd)
    x = Dense(200,activation = 'swish',kernel_regularizer = 'l2')(xadd)
    x = Dense(200,activation = 'LeakyReLU',kernel_regularizer = 'l2')(x)
    out = Dense(1,activation = 'relu',kernel_regularizer = 'l2')(x)

    model = Model(x_in,out)

    return model

def load_feature_e_obs(path_data_X, path_data_y, data_inizio, data_fine, togli_i_NaN=False):
    X = pd.read_csv(path_data_X, index_col=0)
    y = pd.read_csv(path_data_y, index_col=0)
    
    X = X.loc[data_inizio:data_fine]
    y = y.loc[data_inizio:data_fine]
    
    X.index = pd.to_datetime(X.index)
    y.index = pd.to_datetime(y.index)
    
    if togli_i_NaN:
        y = y.dropna()
        X = X.loc[y.index]
    
    return X, y


def calcolo_errori_ss(inganno, prev, era5, obs, indici_SS, stazione, nota):
    if inganno == 'temperatura':
        errori_prev = F_indici_errori_deterministici_temperatura(prev, obs)
        errori_era5 = F_indici_errori_deterministici_temperatura(era5, obs)
    else:
        errori_prev = F_indici_errori_deterministici(prev, obs)
        errori_era5 = F_indici_errori_deterministici(era5, obs)

    errori_prev.columns = [f'{stazione}_prev{nota}']
    errori_era5.columns = [f'{stazione}_era5{nota}']

    ss = pd.DataFrame(np.nan, index=indici_SS, columns=[f'{stazione}_SS{nota}'])

    for indice in indici_SS:
        if indice == 'Pearson':
            ss.loc[indice] = F_skill_score_mirror(float(errori_prev.loc[indice]), float(errori_era5.loc[indice]), 1)
        else:
            ss.loc[indice] = F_skill_score_mirror(float(errori_prev.loc[indice]), float(errori_era5.loc[indice]), 0)

    df_errori = pd.concat([errori_prev, errori_era5, ss], axis=1).loc[indici_SS]
    print(f"\n{tabulate(df_errori, headers='keys')}\n")

    return df_errori

def salva_script_originale(path_name_script_run, path_name_script_salvataggio):
    with open(path_name_script_run) as f:
        script = f.read()
    
    with open(path_name_script_salvataggio, 'w') as f:
        f.write(script)

        
#%%
indici_SS = ['MAE', 'RMSE', 'NMAE', 'NRMSE', 'Pearson']
coord_dir = f'{work_dir}/Regionalizzazione'
era5_dir = f'{work_dir}/ERA5/ERA5_estrazioni/ERA5_bld_blh_cape_d2m_hcc_lcc_mcc_msl_ptype_skt_t2m_tcc_tcw_tp_u10_v10_u100_v100'
obs_dir = f'{work_dir}/Stazioni/mergin_stations/Stazioni_merged_ripulite'
main_out_dir = f'{work_dir}/Kfold_vento_Italia'

out_dir = f'{main_out_dir}/run_{id_script}'
os.makedirs(out_dir, exist_ok=True)

path_name_scipt_run   = f'{main_out_dir}/Kfold_vento_Italia.py'
salva_script_originale(path_name_scipt_run, f'{out_dir}/script_originale.py')

data_inizio = '2012-01-01 01:00:00'
data_fine = '2021-12-31 23:00:00'

coord_train = pd.read_csv(f'{coord_dir}/stazioni_train_RF.csv', index_col=0).sort_values(by=['Latitude'], ascending=False)
stazioni_train = coord_train.index.tolist()

coord_test = pd.read_csv(f'{coord_dir}/stazioni_test_RF_NUOVO_MENO_STAZIONI.csv', index_col=0).sort_values(by=['Latitude'], ascending=False)
stazioni_test = coord_test.index.tolist()

coord_tutte = pd.concat([coord_train, coord_test], axis=0).sort_values(by=['Latitude'], ascending=False)
stazioni_tutte = coord_tutte.index.tolist()
stazioni_tutte = stazioni_tutte

n_fold = 5
test_size = 0.2

kf = KFold(n_fold, random_state=seed, shuffle=True)
fols = list(kf.split(stazioni_tutte))

df_previsioni = pd.DataFrame(np.nan, index=pd.date_range(pd.to_datetime(data_inizio), pd.to_datetime(data_fine), freq='1H'), columns=stazioni_tutte)

for i, (train_index, test_index) in enumerate(kf.split(stazioni_tutte)):
    print(f"Fold {i}:")
    print(f"  Train: index={train_index}")
    print(f"  Test:  index={test_index}\n")

for n, (indici_train, indici_test) in enumerate(kf.split(stazioni_tutte)):

    print(f'Stazioni di train: {coord_tutte.iloc[indici_train].index.tolist()}\n')
    print(f'Stazioni di test: {coord_tutte.iloc[indici_test].index.tolist()}\n')
    
    df_errori = pd.DataFrame()
    
    df_X_train = pd.DataFrame()
    df_y_train = pd.DataFrame()
    
    df_X_val = pd.DataFrame()
    df_y_val = pd.DataFrame()
    
    # Seleziono le stazioni di training e quelle di validation
    
    stazioni_train, stazioni_val = train_test_split(coord_tutte.iloc[indici_train].index.tolist(), test_size=test_size, random_state=seed)
    print(f'Stazioni di validation: {stazioni_val}\n')
    
    print('\nGenero il dataset di training')
    for stazione_train in stazioni_train:
        print(f'{stazione_train}   {stazioni_train.index(stazione_train)+1}/{len(stazioni_train)}')
        
        df_era5_train, df_obs_train = load_feature_e_obs(f'{era5_dir}/{stazione_train}.txt', f'{obs_dir}/{stazione_train}.csv', data_inizio, data_fine, togli_i_NaN=True)
        df_era5_train['ws10_raw'] = np.sqrt(np.power(df_era5_train['u10'], 2) + np.power(df_era5_train['v10'], 2))
        df_era5_train['latitude'] = coord_tutte.loc[stazione_train, 'Latitude']
        df_era5_train['longitude'] = coord_tutte.loc[stazione_train, 'Longitude']
        df_era5_train['altitude'] = coord_tutte.loc[stazione_train, 'Altitude']
        df_era5_train['cosm'] = np.cos(2*np.pi*df_era5_train.index.month/12)
        df_era5_train['sinm'] = np.sin(2*np.pi*df_era5_train.index.month/12)
        df_era5_train['cosh'] = np.cos(2*np.pi*df_era5_train.index.hour/23)
        df_era5_train['sinh'] = np.sin(2*np.pi*df_era5_train.index.hour/23)

        df_X_train = pd.concat([df_X_train, df_era5_train], axis=0)
        df_y_train = pd.concat([df_y_train, df_obs_train], axis=0)

    print('\nGenero il dataset di validation')
    for stazione_val in stazioni_val:
        print(f'{stazione_val}   {stazioni_val.index(stazione_val)+1}/{len(stazioni_val)}')
        
        df_era5_val, df_obs_val = load_feature_e_obs(f'{era5_dir}/{stazione_val}.txt', f'{obs_dir}/{stazione_val}.csv', data_inizio, data_fine, togli_i_NaN=True)
        df_era5_val['ws10_raw'] = np.sqrt(np.power(df_era5_val['u10'], 2) + np.power(df_era5_val['v10'], 2))
        df_era5_val['latitude'] = coord_tutte.loc[stazione_val, 'Latitude']
        df_era5_val['longitude'] = coord_tutte.loc[stazione_val, 'Longitude']
        df_era5_val['altitude'] = coord_tutte.loc[stazione_val, 'Altitude']
        df_era5_val['cosm'] = np.cos(2*np.pi*df_era5_val.index.month/12)
        df_era5_val['sinm'] = np.sin(2*np.pi*df_era5_val.index.month/12)
        df_era5_val['cosh'] = np.cos(2*np.pi*df_era5_val.index.hour/23)
        df_era5_val['sinh'] = np.sin(2*np.pi*df_era5_val.index.hour/23)

        df_X_val = pd.concat([df_X_val, df_era5_val], axis=0)
        df_y_val = pd.concat([df_y_val, df_obs_val], axis=0)
    
    print(f'Nel dataset di training ci sono {df_X_train.shape[0]} samples')
    print(f'Nel dataset di validation ci sono {df_X_val.shape[0]} samples')
    print(f'Rapporto: {df_X_val.shape[0]/df_X_train.shape[0]} (test_size={test_size})')
    continue
    # scaler = MinMaxScaler(feature_range=(0,1))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_X_train)
    X_val = scaler.transform(df_X_val)

    early_stop = EarlyStopping(**{'monitor': 'val_loss', 'patience': 20, 'verbose': 2, 'mode': 'min', 'restore_best_weights': True, 'start_from_epoch': 0})

    # '''
    modello = Sequential()
    modello.add(Input(shape=(df_X_train.shape[1]), name='input'))
    modello.add(Dense(units=100, activation='relu', name='hidden_1'))
    modello.add(Dense(units=100, activation='relu', name='hidden_2'))
    modello.add(Dense(units=100, activation='relu', name='hidden_3'))
    modello.add(Dense(units=1, activation='relu', name='output'))
    # '''
    # modello = model_regr((X_train.shape[1]))

    modello.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss=tf.keras.losses.MeanSquaredError())

    history = modello.fit(x=X_train, y=df_y_train.values, validation_data=(X_val, df_y_val.values), callbacks=[early_stop], **{'batch_size': 32, 'epochs': 5, 'verbose': 0, 'shuffle': True})
    # history = modello.fit(x=X_train, y=y_train, validation_data=(X_val, y_val), **{'batch_size': 32, 'epochs': 10, 'verbose': 2, 'shuffle': True})

    # pd.DataFrame(history.history)[['loss', 'val_loss']].plot()
    # plt.show()
    
    for stazione_test in coord_tutte.iloc[indici_test].index.tolist():
        print(f'{stazione_test}   {coord_tutte.iloc[indici_test].index.tolist().index(stazione_test)+1}/{len(coord_tutte.iloc[indici_test].index.tolist())}')
        
        df_X_test, df_y_test = load_feature_e_obs(f'{era5_dir}/{stazione_test}.txt', f'{obs_dir}/{stazione_test}.csv', data_inizio, data_fine, togli_i_NaN=True)
        df_X_test['ws10_raw'] = np.sqrt(np.power(df_X_test['u10'], 2) + np.power(df_X_test['v10'], 2))
        df_X_test['latitude'] = coord_tutte.loc[stazione_test, 'Latitude']
        df_X_test['longitude'] = coord_tutte.loc[stazione_test, 'Longitude']
        df_X_test['altitude'] = coord_tutte.loc[stazione_test, 'Altitude']
        df_X_test['cosm'] = np.cos(2*np.pi*df_X_test.index.month/12)
        df_X_test['sinm'] = np.sin(2*np.pi*df_X_test.index.month/12)
        df_X_test['cosh'] = np.cos(2*np.pi*df_X_test.index.hour/23)
        df_X_test['sinh'] = np.sin(2*np.pi*df_X_test.index.hour/23)
        
        X_test = scaler.transform(df_X_test)
        previsione = modello.predict(X_test, verbose=0).squeeze()

        df_previsioni[stazione_test] = pd.DataFrame(previsione, index=df_X_test.index, columns=[stazione_test])
        
        df_errori_test = calcolo_errori_ss('', previsione, df_X_test['ws10_raw'].squeeze().values, df_y_test.squeeze().values, indici_SS, stazione_test, '')
        
        df_errori = pd.concat([df_errori, df_errori_test], axis=1)
    
    df_errori.to_csv(f'{out_dir}/df_errori_kfold_{n}.csv', index=True, header=True, mode='w', na_rep=np.nan)
    df_previsioni.to_csv(f'{out_dir}/df_previsioni.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
print('\n\nDone')


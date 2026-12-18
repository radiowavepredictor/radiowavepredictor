import numpy as np
from numpy.random import RandomState
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from collections import Counter

from common.utils.tra_func import array_of_array_to_dataset, mw_to_dbm
from common import tra_predict, SaveConfig, TransformerConfig
from configs.schema import SimulationConfig
from function import make_rice_fading,make_shadowing,make_pathloss,make_rice_shadowing,make_rice_pathloss,make_shadow_pathloss,make_rice_shadow_pathloss

 

### シミュレーション用のデータセット(入力と答え)をdata_set_num分用意する関数(マルチパス版)
def make_rice_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # 中上ライスの応答波の配列 [h1,h2,h3…] を作る
    rice_wave_arr = []
    for _ in range(simu_cfg.data_set_num):
        rice_wave_arr.append(make_rice_fading(simu_cfg,rnd))
    rice_wave_arr = np.array(rice_wave_arr)
    power_rice_wave_arr = np.abs(rice_wave_arr) ** 2
    power_db_rice_wave_arr = mw_to_dbm(power_rice_wave_arr)

    plt.figure(figsize=(10,4))
    plt.plot(rice_wave_arr[0])
    plt.grid(True)
    plt.show()

    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(power_db_rice_wave_arr.reshape(-1, 1))
    data_norm_arr = scaler.transform(power_db_rice_wave_arr.reshape(-1, 1)).reshape(
        power_db_rice_wave_arr.shape
    )

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)
    return dataset, scaler


### 中上ライスデータセットを訓練用、検証用と用意する
def make_rice_learning_dataset(
    simu_cfg: SimulationConfig, tra_cfg: TransformerConfig, rnd: RandomState
):
    train_dataset, scaler = make_rice_dataset(tra_cfg, simu_cfg, rnd)
    # 検証用のデータセットをつくるために、データセットの数を訓練用の1/4に゙設定し直す
    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )
    val_dataset, scaler = make_rice_dataset(tra_cfg, val_simu_cfg, rnd, scaler)
    return train_dataset, val_dataset, scaler






###シミュレーション用のデータセット(シャドウイング版)
def make_shadow_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # シャドウイングの応答波の配列 [h1,h2,h3…] を作る
    shadow_wave_arr = []
    for _ in range(simu_cfg.data_set_num):
        shadow_wave_arr.append(make_shadowing(simu_cfg,rnd))
    shadow_wave_arr = np.array(shadow_wave_arr)

    plt.figure(figsize=(10,4))
    plt.plot(shadow_wave_arr[0])
    plt.grid(True)
    plt.show()

   
    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(shadow_wave_arr.reshape(-1, 1))
    data_norm_arr = scaler.transform(shadow_wave_arr.reshape(-1, 1)).reshape(
        shadow_wave_arr.shape
    )

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)
    return dataset, scaler


def make_shadow_learning_dataset(
        simu_cfg,tra_cfg,rnd
):
    train_dataset, scaler = make_shadow_dataset(tra_cfg, simu_cfg, rnd)
    # 検証用のデータセットをつくるために、データセットの数を訓練用の1/4に゙設定し直す
    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )
    val_dataset, scaler = make_shadow_dataset(tra_cfg, val_simu_cfg, rnd, scaler)
    return train_dataset, val_dataset, scaler






#シミュレーション用のデータセット(パスロス版)
def make_pathloss_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # マルチパスの波形を作成
    pathloss_wave_arr = []

    for _ in range(simu_cfg.data_set_num):
        pathloss_wave_arr.append(
            make_pathloss(simu_cfg, rnd)
        )

    pathloss_wave_arr = np.array(pathloss_wave_arr)

    dist = np.linspace(0,100,simu_cfg.data_num)

    #plt.figure(figsize=(10, 4))
    #plt.plot(dist,pathloss_wave_arr[0])
    #plt.title("training arr")
    #plt.grid(True)
    #plt.show()
     
    #学習波形をすべてプロット
    plt.figure(figsize=(10, 4))

    for i in range(simu_cfg.data_set_num):
        plt.plot(
            dist,
            pathloss_wave_arr[i],
            alpha=1.0,
            linewidth=0.8
        )

    plt.title(f"training arr (N={simu_cfg.data_set_num})")
    plt.xlabel("Distance [m]")
    plt.ylabel("Receive Power [dB]")
    plt.grid(True)
    plt.show()

    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(pathloss_wave_arr.reshape(-1, 1))

    data_norm_arr = scaler.transform(
        pathloss_wave_arr.reshape(-1, 1)
    ).reshape(pathloss_wave_arr.shape)

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)

    return dataset, scaler


def make_pathloss_learning_dataset(
    simu_cfg: SimulationConfig,
    tra_cfg: TransformerConfig,
    rnd: RandomState,
):
    train_dataset, scaler = make_pathloss_dataset(
        tra_cfg,
        simu_cfg,
        rnd,
    )

    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )

    val_dataset, scaler = make_pathloss_dataset(
        tra_cfg,
        val_simu_cfg,
        rnd,
        scaler,
    )

    return train_dataset, val_dataset, scaler





###シミュレーション用のデータセット(マルチパス＋シャドウイング版)
def make_rice_shadow_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # シャドウイングの応答波の配列 [h1,h2,h3…] を作る
    rice_shadow_wave_arr = []
    for _ in range(simu_cfg.data_set_num):
        rice_shadow_wave_arr.append(make_rice_shadowing(simu_cfg,rnd))
    rice_shadow_wave_arr = np.array(rice_shadow_wave_arr)

    plt.figure(figsize=(10,4))
    plt.plot(rice_shadow_wave_arr[0])
    plt.grid(True)
    plt.show()

   
    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(rice_shadow_wave_arr.reshape(-1, 1))
    data_norm_arr = scaler.transform(rice_shadow_wave_arr.reshape(-1, 1)).reshape(
        rice_shadow_wave_arr.shape
    )

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)
    return dataset, scaler


def make_rice_shadow_learning_dataset(
        simu_cfg,tra_cfg,rnd
):
    train_dataset, scaler = make_rice_shadow_dataset(tra_cfg, simu_cfg, rnd)
    # 検証用のデータセットをつくるために、データセットの数を訓練用の1/4に゙設定し直す
    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )
    val_dataset, scaler = make_rice_shadow_dataset(tra_cfg, val_simu_cfg, rnd, scaler)
    return train_dataset, val_dataset, scaler







def make_rice_pathloss_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # マルチパス＋距離特性の波形を作成
    rice_pathloss_wave_arr = []

    for _ in range(simu_cfg.data_set_num):
        rice_pathloss_wave_arr.append(
            make_rice_pathloss(simu_cfg, rnd)
        )

    rice_pathloss_wave_arr = np.array(rice_pathloss_wave_arr)

    dist = np.linspace(0, 100, simu_cfg.data_num)

    plt.figure(figsize=(10, 4))
    plt.plot(dist,rice_pathloss_wave_arr[0])
    plt.title("training arr")
    plt.grid(True)
    plt.show()


    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(rice_pathloss_wave_arr.reshape(-1, 1))

    data_norm_arr = scaler.transform(
        rice_pathloss_wave_arr.reshape(-1, 1)
    ).reshape(rice_pathloss_wave_arr.shape)

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)

    return dataset, scaler


def make_rice_pathloss_learning_dataset(
    simu_cfg: SimulationConfig,
    tra_cfg: TransformerConfig,
    rnd: RandomState,
):
    train_dataset, scaler = make_rice_pathloss_dataset(
        tra_cfg,
        simu_cfg,
        rnd,
    )

    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )

    val_dataset, scaler = make_rice_pathloss_dataset(
        tra_cfg,
        val_simu_cfg,
        rnd,
        scaler,
    )

    return train_dataset, val_dataset, scaler





def make_shadow_pathloss_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # シャドウイング＋距離特性の波形を作成
    shadow_pathloss_wave_arr = []

    for _ in range(simu_cfg.data_set_num):
        shadow_pathloss_wave_arr.append(
            make_shadow_pathloss(simu_cfg, rnd)
        )

    shadow_pathloss_wave_arr = np.array(shadow_pathloss_wave_arr)

    dist = np.linspace(0, 100, simu_cfg.data_num)

    plt.figure(figsize=(10, 4))
    plt.plot(dist,shadow_pathloss_wave_arr[0])
    plt.title("training arr")
    plt.grid(True)
    plt.show()

    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(shadow_pathloss_wave_arr.reshape(-1, 1))

    data_norm_arr = scaler.transform(
        shadow_pathloss_wave_arr.reshape(-1, 1)
    ).reshape(shadow_pathloss_wave_arr.shape)

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)

    return dataset, scaler


def make_shadow_pathloss_learning_dataset(
    simu_cfg: SimulationConfig,
    tra_cfg: TransformerConfig,
    rnd: RandomState,
):
    train_dataset, scaler = make_shadow_pathloss_dataset(
        tra_cfg,
        simu_cfg,
        rnd,
    )

    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )

    val_dataset, scaler = make_shadow_pathloss_dataset(
        tra_cfg,
        val_simu_cfg,
        rnd,
        scaler,
    )

    return train_dataset, val_dataset, scaler






def make_rice_shadow_pathloss_dataset(
    tra_cfg: TransformerConfig,
    simu_cfg: SimulationConfig,
    rnd: RandomState,
    scaler: StandardScaler | None = None,
):
    # マルチパス＋シャドウイング＋距離特性の波形を作成
    rice_shadow_pathloss_wave_arr = []

    for _ in range(simu_cfg.data_set_num):
        rice_shadow_pathloss_wave_arr.append(
            make_rice_shadow_pathloss(simu_cfg, rnd)
        )

    rice_shadow_pathloss_wave_arr = np.array(rice_shadow_pathloss_wave_arr)

    dist = np.linspace(0, 100, simu_cfg.data_num)

    plt.figure(figsize=(10, 4))
    plt.plot(dist,rice_shadow_pathloss_wave_arr[0])
    plt.title("training arr")
    plt.grid(True)
    plt.show()

    # 標準化
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(rice_shadow_pathloss_wave_arr.reshape(-1, 1))

    data_norm_arr = scaler.transform(
        rice_shadow_pathloss_wave_arr.reshape(-1, 1)
    ).reshape(rice_shadow_pathloss_wave_arr.shape)

    dataset = array_of_array_to_dataset(data_norm_arr, tra_cfg)

    return dataset, scaler

def make_rice_shadow_pathloss_learning_dataset(
    simu_cfg: SimulationConfig,
    tra_cfg: TransformerConfig,
    rnd: RandomState,
):
    train_dataset, scaler = make_rice_shadow_pathloss_dataset(
        tra_cfg,
        simu_cfg,
        rnd,
    )

    val_simu_cfg = simu_cfg.model_copy(
        update={"data_set_num": simu_cfg.data_set_num // 4}
    )

    val_dataset, scaler = make_rice_shadow_pathloss_dataset(
        tra_cfg,
        val_simu_cfg,
        rnd,
        scaler,
    )

    return train_dataset, val_dataset, scaler

def predict_multiple_waves(
    model,
    scaler: StandardScaler,
    rnd:RandomState,
    simu_cfg: SimulationConfig,
    #rnn_cfg: RnnConfig,
    tra_cfg: TransformerConfig,
    save_cfg: SaveConfig,
):
    """
    複数のデータセットで予測を行いrmseの平均を算出する
    1回目のデータセットだけ詳細な情報を返す
    """
    # 中上ライスのデータを取得(kerasモデルに渡せるように加工されていない状態)
    #shadow_db=make_shadowing(simu_cfg,rnd)
    predict_num = simu_cfg.predicted_dataset_num
    rmse_sum = Counter({})
    for i in range(predict_num):

        #マルチパスフェージングのみ
        #fading_data = make_rice_fading(simu_cfg,rnd)
        #power = np.abs(fading_data) ** 2
        #power_db = 10 * np.log10(power)
        #power_db = power_db.reshape(-1, 1)
        #rice_data=make_rice_fading(simu_cfg,rnd)
        #input_data=rice_data.reshape(-1,1)

        #シャドウイングのみ
        #shadow_data=make_shadowing(simu_cfg,rnd)
        #input_data=shadow_data.reshape(-1,1)

        # パスロスのみ
        #pathloss_data = -make_path_loss(simu_cfg,rnd)
        #input_data = pathloss_data.reshape(-1, 1)

        #マルチパスとシャドウイング統合
        #rice_shadow_data=make_rice_shadowing(simu_cfg,rnd)
        #input_data=rice_shadow_data.reshape(-1,1)

        #マルチパスとパスロスの統合
        #rice_pathloss_data=make_rice_pathloss(simu_cfg,rnd)
        #input_data=rice_pathloss_data.reshape(-1,1)

        #シャドウイングとパスロスの統合
        #shadow_pathloss_data=make_shadow_pathloss(simu_cfg,rnd)
        #input_data=shadow_pathloss_data.reshape(-1,1)

        #マルチパス、シャドウイング、距離特性
        rice_shadow_pathloss_data = make_rice_shadow_pathloss(simu_cfg, rnd)
        input_data = rice_shadow_pathloss_data.reshape(-1, 1)
    
        plt.close("all")
        result_i = tra_predict(
           model,
            input_data,
            scaler,
            tra_cfg,
            save_cfg.plot_start,
            save_cfg.plot_range,
            simu_cfg.delta_d,
        )
        if i == 0:
            first_result = result_i
        rmse_sum += Counter(result_i.rmse)


    rmse_mean_dict = {}
    for key, value in rmse_sum.items():
        rmse_mean_dict[f"mean-{key}"] = value / predict_num
    return first_result, rmse_mean_dict





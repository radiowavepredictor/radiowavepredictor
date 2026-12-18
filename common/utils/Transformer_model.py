import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt 
import time
from dataclasses import dataclass

from keras import Input, Model
from keras.layers import Dense, MultiHeadAttention
from keras.layers import LayerNormalization
from keras.layers import Lambda,Embedding
from keras.callbacks import EarlyStopping
from keras.utils import timeseries_dataset_from_array
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from common.schema.config import TransformerConfig
from common.utils.tra_func import predict_plot_setting

# =========================
# 1. Transformerモデルを作る
# =========================


def create_Transformer_model(
        dataset,
        val_dataset,
        tra_cfg:TransformerConfig,
        verbose=1,
):


 in_features = tra_cfg.in_features
 d_model=tra_cfg.d_model
 input_len=tra_cfg.input_len
 num_heads=tra_cfg.num_heads
 key_dim=tra_cfg.key_dim

 inputs = Input(shape=(input_len, in_features))

 x=Dense(d_model)(inputs)

 positions = tf.range(start=0, limit=input_len, delta=1)

 position_embedding = Embedding(
    input_dim=input_len,
    output_dim=d_model
)(positions)

 x=x+position_embedding

 attention = MultiHeadAttention(
    num_heads,
    key_dim
)(x, x)

 x = LayerNormalization()(x + attention)

 ffn=Dense(d_model*4, activation="relu")(x)

 ffn=Dense(d_model)(ffn)

 x = LayerNormalization()(x + ffn)

 x=Lambda(lambda t: t[:,-1,:])(x)

 outputs = Dense(tra_cfg.out_steps_num)(x)

 model = Model(inputs, outputs)

 optimizer = tra_cfg.optimizer_class(
    learning_rate=tra_cfg.learning_rate
)

 model.compile(
    optimizer=optimizer,
    loss="mse"
)

 if verbose==1:
  model.summary()
 

 start_time = time.time()

 history = model.fit(
        dataset,
        epochs=tra_cfg.epochs,
        validation_data=val_dataset,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                mode="auto",
                patience=tra_cfg.patience
            )
        ],
        verbose=str(verbose),
    )

 end_time = time.time()
 training_time = end_time - start_time

 history_figure = plt.figure()
 plt.plot(history.history["loss"], label="loss")
 plt.plot(history.history["val_loss"], label="val_loss")
 plt.legend()

 return {
        "history_figure": history_figure,
        "training_time": training_time,
        "model": model,
    }


@dataclass
class PredictResult():
    true_data: np.ndarray
    predict_data: dict
    predict_figure: dict
    rmse: dict
    predict_time: float

def predict(
    model,
    data: np.ndarray,
    scaler: StandardScaler,
    tra_cfg: TransformerConfig,
    plot_start,
    plot_range,
    sampling_rate,
    verbose=1,
)->PredictResult:
    """
    Parameters
    ----------
    data : np.ndarray
        (各データ長,入力特徴量の数)の2次元行列を期待しています
        特徴量が一つの場合はreshape(-1,1)してください
    ----------
    """
    norm_data = scaler.transform(data)

    x = timeseries_dataset_from_array(
        norm_data,
        targets=None,
        sequence_length=tra_cfg.input_len,
        batch_size=tra_cfg.predict_batch_size,
        shuffle=False,
    )

    start_time = time.time()
    predicted = model.predict(x, verbose=verbose)
    end_time = time.time()
    predict_time = end_time - start_time
    denormalized_predicted = scaler.inverse_transform(predicted)

    predicted_arr = [
        denormalized_predicted[: -i - 1, i].reshape(-1, 1)
        for i in range(tra_cfg.out_steps_num)
    ]
    predict_data_dict = {f"step-{i+1}": value for i, value in enumerate(predicted_arr)}
    # 予測ステップ数分のrmseをつくる
    rmse_arr = np.array(
        [
            np.sqrt(np.mean((predicted_arr[i] - data[tra_cfg.input_len + i :]) ** 2))
            for i in range(tra_cfg.out_steps_num)
        ]
    )
    rmse_dict = {f"rmse-{i+1}": v for i, v in enumerate(rmse_arr)}

    x_arange_true = np.arange(plot_start, plot_start + plot_range) 
    # plotするときに単位を距離にするための処理
    # 今はサンプル数にしている、距離にしたいときは*sampling_rateを追加する
    predict_fig_dict = {}

    for i in range(tra_cfg.out_steps_num):
        x_arange_predict, predict_index = predict_plot_setting(
            tra_cfg.input_len, sampling_rate, plot_start, plot_range, i + 1
        )

        fig = plt.figure()

        plt.xlabel("sample")
        plt.ylabel("ReceivedPower[dBm]")

        arange=np.arange(plot_range)

        # true_data
        plt.plot(
            x_arange_true,
            data[plot_start : plot_start + plot_range],
            color="r",
            alpha=0.5,
            label="true_data",
        )
        # predict_data (iステップ目)
        plt.plot(
            x_arange_predict,
            denormalized_predicted[predict_index, i],
            color="g",
            label=f"predict_step_{i+1}",
        )

        plt.legend()
        plt.title(f"Prediction Step {i+1}")
        plt.show()

        predict_fig_dict[f"step-{i+1}"] = fig

    return PredictResult(
        rmse=rmse_dict,
        true_data= data,
        predict_data=predict_data_dict,
        predict_figure= predict_fig_dict,
        predict_time= predict_time,
    )

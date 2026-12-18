import numpy as np
import matplotlib.pyplot as plt

from keras import Input, Model
from keras.layers import SimpleRNN, Dense
from sklearn.metrics import mean_squared_error


# =========================
# データ作成
# =========================

input_len = 50

t = np.linspace(0, 100, 1000)
data = np.sin(t)

X = []
y = []

for i in range(len(data) - input_len):
    X.append(data[i:i + input_len])
    y.append(data[i + input_len])

X = np.array(X)
y = np.array(y)

X = X.reshape(-1, input_len, 1)

print("Xの形:", X.shape)
print("yの形:", y.shape)


# =========================
# RNNモデル
# =========================

inputs = Input(shape=(input_len, 1))

x = SimpleRNN(32)(inputs)

outputs = Dense(1)(x)

model = Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()


# =========================
# 学習
# =========================

model.fit(
    X,
    y,
    epochs=20,
    batch_size=32
)


# =========================
# 予測
# =========================

y_pred = model.predict(X)


# =========================
# RMSE
# =========================

rmse = np.sqrt(
    mean_squared_error(
        y,
        y_pred[:, 0]
    )
)

print("RNN RMSE:", rmse)


# =========================
# グラフ
# =========================

plt.figure(figsize=(10, 5))

plt.plot(y, label="Correct value")
plt.plot(y_pred[:, 0], label="RNN Predict")

plt.xlabel("datanumber")
plt.ylabel("sin(t)")
plt.legend()

plt.show()
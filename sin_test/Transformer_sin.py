import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt 
from keras import Input, Model
from keras.layers import Dense, MultiHeadAttention
from keras.layers import LayerNormalization
from keras.layers import Lambda,Embedding
from sklearn.metrics import mean_squared_error


# =========================
# 1. 学習データを作る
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


plt.plot(t, data)
plt.xlabel("t")
plt.ylabel("sin(t)")
plt.show()


# =========================
# 2. Transformerモデルを作る
# =========================

in_features = 1
d_model=32
inputs = Input(shape=(input_len, in_features))

x=Dense(d_model)(inputs)

positions = tf.range(start=0, limit=input_len, delta=1)

position_embedding = Embedding(
    input_dim=input_len,
    output_dim=d_model
)(positions)

x=inputs+position_embedding

attention = MultiHeadAttention(
    num_heads=4,
    key_dim=16
)(x, x)

x = LayerNormalization()(x + attention)

x=Lambda(lambda t: t[:,-1,:])(x)

outputs = Dense(1)(x)

model = Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

model.fit(
    X,
    y,
    epochs=20,
    batch_size=32
)


#予測

# 予測
y_pred = model.predict(X)

# RMSE計算
rmse = np.sqrt(mean_squared_error(y, y_pred[:, 0]))

print("RMSE:", rmse)

# 予測結果をプロット
plt.figure(figsize=(10, 5))
plt.plot(y, label="Correct value")
plt.plot(y_pred[:, 0], label="Transformer_Predict")
plt.xlabel("datanumber")
plt.ylabel("sin(t)")
plt.legend()
plt.show()
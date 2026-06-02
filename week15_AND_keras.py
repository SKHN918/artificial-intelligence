from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense, Dropout, Activation
from tensorflow.keras.optimizers import Adam, SGD
import numpy as np

x_data = [[0, 0],
          [0, 1],
          [1, 0],
          [1, 1]]
y_data = [[0],
          [1],
          [1],
          [0]]
x_data = np.array(x_data, dtype=np.float32)
y_data = np.array(y_data, dtype=np.float32)

model = Sequential()
model.add(InputLayer([2]))
model.add(Dense(2))
model.add(Activation('sigmoid'))
model.add(Dense(1))
model.add(Activation('sigmoid'))

#optimizer = Adam(lr=0.1) # learning rate
optimizer = SGD(learning_rate=0.5) # learning rate
model.compile(loss='binary_crossentropy', metrics=['accuracy'], optimizer=optimizer)

model.summary()

history = model.fit(x_data, y_data, batch_size=1, epochs=500)

import matplotlib.pyplot as plt

plt.plot(history.history['loss'], 'y', label='train loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.show()

plt.plot(history.history['accuracy'], 'y', label='train acc')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.show()

hypothesis = model.predict(x_data)
print(hypothesis)

predicted = hypothesis > 0.5
print(predicted)

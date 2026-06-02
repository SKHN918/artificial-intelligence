from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import numpy as np

(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
X_train /= 255
X_test /= 255

classes = 10
Y_train = to_categorical(Y_train, classes)
Y_test =  to_categorical(Y_test, classes)

input_size = 784 # 입력 갯수
batch_size = 100 # 한번에 학습할 데이터 갯수
epochs = 20 # 학습 반복횟수

Y_train[0]

model = Sequential()
model.add(InputLayer([input_size]))
model.add(Dense(400))
model.add(Activation('relu'))
model.add(Dense(classes))
model.add(Activation('softmax'))

model.summary()

optimizer = Adam(learning_rate=0.01)
model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=optimizer)

history = model.fit(X_train, Y_train, batch_size=batch_size, epochs=epochs, verbose=1)

import matplotlib.pyplot as plt

plt.plot(history.history['loss'], 'y', label='train loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.show()

plt.plot(history.history['accuracy'], 'y', label='train acc')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.show()

score = model.evaluate(X_test, Y_test, verbose=1)
print('\n''Test accuracy:', score[1])

preds = model.predict(X_test)

y_true = np.argmax(Y_test, axis=1)
preds = np.argmax(preds, axis=1)

import seaborn as sns
from sklearn.metrics import confusion_matrix

x_lab = [0,1,2,3,4,5,6,7,8,9]
y_lab = [0,1,2,3,4,5,6,7,8,9]

conf_matrix = confusion_matrix(y_true, preds)
conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] # 갯수가 아닌 비율로 표시하고 싶을 경우 주석 해제
plt.figure(figsize=(7,5)) # 그림의 size 지정
aa = sns.heatmap(conf_matrix, xticklabels = x_lab, yticklabels = y_lab, annot=True, fmt=".3f", cmap=plt.cm.binary)#, vmin = 0.0, vmax = 1.0)
plt.yticks(rotation='horizontal')
plt.tight_layout()

from sklearn.metrics import classification_report

print('Classification Report')
print(classification_report(y_true, preds, digits=4))

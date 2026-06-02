#import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import numpy as np
import matplotlib.pyplot as plt

x_data = [[1,2], [2,3], [3,1], [4,3], [5,3], [6,2]]
y_data = [[0],[0],[0],[1],[1],[1]]

X = tf.placeholder(tf.float32, shape=[None, 2])
Y = tf.placeholder(tf.float32, shape=[None, 1])
# input = 2, output = 1
W = tf.Variable(tf.random_normal([2,1]), name='weight')
# output = 1
b = tf.Variable(tf.random_normal([1]), name='bias')

# sigmoid function 은 우리의 가설 H(X) = 1/(1+e^(-w.transpose * X))
hypothesis = tf.sigmoid(tf.matmul(X, W) + b)

# 새롭게 정의된 비용함수
cost = -tf.reduce_mean(Y * tf.log(hypothesis) + (1 - Y) * (tf.log(1 - hypothesis)))
# 최적화 알고리즘 - 경사하강법
train = tf.train.GradientDescentOptimizer(learning_rate=0.01).minimize(cost)
# 예측값 H(X) > 0.5 is true, else false
predicted = tf.cast(hypothesis > 0.5, dtype=tf.float32)
# 정확도 계산
accuracy = tf.reduce_mean(tf.cast(tf.equal(predicted, Y), dtype=tf.float32))

sess = tf.InteractiveSession()

sess.run(tf.global_variables_initializer())

vcost = []

for step in range(10001):
  cost_val, _ = sess.run([cost, train], feed_dict={X:x_data, Y:y_data})
  vcost.append(cost_val)
  if step % 1000 == 0:
    print(step, '\t', cost_val)

plt.plot(vcost)
plt.xlabel('epoch')
plt.ylabel('cost')

h, c, a = sess.run([hypothesis, predicted, accuracy], feed_dict={X:x_data, Y:y_data})
print(h)
print(c)
print(a)

sess.run(hypothesis,feed_dict={X:[[5,3]]})

sess.run(hypothesis,feed_dict={X:[[100,100]]})

sess.run(hypothesis,feed_dict={X:[[0,-5]]})



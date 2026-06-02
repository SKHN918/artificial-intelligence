import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import matplotlib.pyplot as plt

x_train = [1, 2, 3]

y_train = [2+0.1, 4-0.2, 6+0.15]

plt.plot(x_train, y_train,'.-')
plt.xlabel('X')
plt.ylabel('Y')

# w, b 초기값 설정 - 자유롭게 변경해볼 것
w0 = 7;
b0 = -10;
W = tf.Variable(w0*tf.ones([1]), name='weight')
b = tf.Variable(b0*tf.ones([1]), name='bias')

hypothesis = x_train * W + b

cost = tf.reduce_mean(tf.square(hypothesis - y_train))

optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.3) # learning_rate 값을 바꿔가며 테스트 해볼 것
train = optimizer.minimize(cost)

sess = tf.Session()

sess.run(tf.global_variables_initializer())

# epoch: 반복횟수
nb_epoch = 2000

# w, b, cost 값의 변화를 저장할 변수 정의
vw = []
vb = []
vcost = []

for step in range(nb_epoch+1):
  sess.run(train)
  w1 = sess.run(W)[0] # slope
  b1 = sess.run(b)[0] # bias
  cost1 = sess.run(cost)
  vw.append(w1)
  vb.append(b1)
  vcost.append(cost1)
  if step % 100 == 0: # 100번마다 결과 출력해보기 (monitoring 목적)
    print(step, '--', cost1, '--', w1, '--', b1)

w1 = sess.run(W)[0] # slope
b1 = sess.run(b)[0] # bias
str1 = 'y={:.3}x + {:.3}'.format(w1, b1)
print(w1, b1)
print(str1)

# regression 결과 그려보기
plt.figure(1)
plt.plot(x_train, y_train,'o')
x1 = np.min(x_train)-1, np.max(x_train)+1
y1 = np.dot(w1,x1) + b1
plt.plot(x1, y1)
plt.grid()
plt.xlabel('x')
plt.ylabel('y')
plt.title(str1)

# 학습하는 동안 b의 변화 보기
plt.plot(vb)
plt.grid()
plt.xlabel('epoch')
plt.ylabel('b')

# 학습하는 동안 w의 변화 보기
plt.plot(vw)
plt.grid()
plt.xlabel('epoch')
plt.ylabel('w')

# 학습하는 동안 cost의 변화 보기
plt.plot(vcost)
plt.grid()
plt.xlabel('epoch')
plt.ylabel('cost')

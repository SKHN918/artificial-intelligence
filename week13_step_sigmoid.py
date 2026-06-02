import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-10.0, 10.0, 0.1)

def step_function(x):
  return np.array(x>0, dtype=np.int)

y0 = step_function(x)

plt.plot(x, y0)
plt.grid()
plt.show()

def sigmoid(x):
  return 1 / (1 + np.exp(-x))

y1 = sigmoid(x)

plt.plot(x, y1)
plt.grid()
plt.show()

def sigmoid2(w, x):
  return 1 / (1 + np.exp(-w * x))

y2 = sigmoid2(1, x)

plt.plot(x, y2)
plt.grid()
plt.show()

for i in range(10):
  w = 0.2 * (i+1)
  y2 = sigmoid2(w, x)
  plt.plot(x, y2)
  print(w)
plt.grid()

def sigmoid3(w, b, x):
  return 1 / (1 + np.exp(-w* (x - b)))

y3 = sigmoid3(1, 1, x)

plt.plot(x, y3)
plt.grid()
plt.plot()

for i in range(11):
  b = i - 5
  y3 = sigmoid3(1, b, x)
  plt.plot(x, y3)
  plt.plot()
  print(b)
plt.grid()



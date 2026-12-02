import numpy as np
from tensorflow.keras import utils
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model





model = load_model("mnist_cnn.keras")
(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0
y_test = utils.to_categorical(y_test, 10)

# точность на тестовой выборке
test_loss, test_acc = model.evaluate(x_test, y_test)
print("Точность модели:", test_acc)

# предсказание цифры для первого изображения
pred = model.predict(x_test[:1])
print("Распознанная цифра:", np.argmax(pred[0]))
import numpy as np

class LinUCB:
    def __init__(self, d=3, alpha=1.0):
        self.A = np.eye(d)
        self.b = np.zeros(d)
        self.alpha = alpha

    def predict(self, x):
        A_inv = np.linalg.inv(self.A)
        theta = A_inv @ self.b
        mean = x @ theta
        var = np.sqrt(x @ A_inv @ x)
        return mean + self.alpha * var

    def update(self, x, r):
        self.A += np.outer(x, x)
        self.b += r * x
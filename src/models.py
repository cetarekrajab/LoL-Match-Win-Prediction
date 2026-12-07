import numpy as np

from metrics import log_loss


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


# logistic regression trained with full-batch gradient descent and L2 penalty
class LogisticRegression:
    def __init__(self, lr=0.1, epochs=300, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def fit(self, X, y, X_val=None, y_val=None):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        self.history = {"train_loss": [], "val_loss": []}
        for _ in range(self.epochs):
            err = self.predict_proba(X) - y
            self.w -= self.lr * (X.T @ err / n + self.l2 * self.w)
            self.b -= self.lr * err.mean()
            self.history["train_loss"].append(log_loss(y, self.predict_proba(X)))
            if X_val is not None:
                self.history["val_loss"].append(log_loss(y_val, self.predict_proba(X_val)))
        return self


# one hidden layer (ReLU) + sigmoid output, mini-batch SGD with momentum, L2, early stopping
class NeuralNet:
    def __init__(self, hidden=16, lr=0.05, epochs=100, l2=0.0, batch=128,
                 momentum=0.9, patience=None, seed=0):
        self.hidden, self.lr, self.epochs, self.l2 = hidden, lr, epochs, l2
        self.batch, self.momentum, self.patience, self.seed = batch, momentum, patience, seed

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(Z1, 0)
        return Z1, A1, sigmoid(A1 @ self.W2 + self.b2).ravel()

    def predict_proba(self, X):
        return self.forward(X)[2]

    def fit(self, X, y, X_val=None, y_val=None):
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, np.sqrt(1 / self.hidden), (self.hidden, 1))
        self.b2 = np.zeros(1)
        params = [self.W1, self.b1, self.W2, self.b2]
        vel = [np.zeros_like(p) for p in params]
        self.history = {"train_loss": [], "val_loss": []}
        best, best_params, wait = np.inf, None, 0

        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch):
                idx = order[s:s + self.batch]
                xb, yb = X[idx], y[idx]
                Z1, A1, P = self.forward(xb)
                dZ2 = ((P - yb) / len(idx))[:, None]
                dW2 = A1.T @ dZ2 + self.l2 * self.W2
                dZ1 = (dZ2 @ self.W2.T) * (Z1 > 0)
                dW1 = xb.T @ dZ1 + self.l2 * self.W1
                for p, v, g in zip(params, vel, (dW1, dZ1.sum(0), dW2, dZ2.sum(0))):
                    v *= self.momentum
                    v -= self.lr * g
                    p += v

            self.history["train_loss"].append(log_loss(y, self.predict_proba(X)))
            if X_val is None:
                continue
            val = log_loss(y_val, self.predict_proba(X_val))
            self.history["val_loss"].append(val)
            if self.patience:
                if val < best - 1e-5:
                    best, best_params, wait = val, [p.copy() for p in params], 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break

        if best_params is not None:
            for p, bp in zip(params, best_params):
                p[...] = bp
        return self

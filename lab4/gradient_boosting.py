import numpy as np

from decision_tree_regressor import DecisionTreeRegressorManual


class GradientBoostingRegressorManual:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.initial_prediction = None
        self.trees = []
        self.train_rmse_history = []
        self.val_rmse_history = []

    def _rmse(self, y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float)

        self.initial_prediction = np.mean(y)
        self.trees = []
        self.train_rmse_history = []
        self.val_rmse_history = []

        train_prediction = np.full(len(y), self.initial_prediction)

        if X_val is not None:
            val_prediction = np.full(len(y_val), self.initial_prediction)

        for _ in range(self.n_estimators):
            residuals = y - train_prediction

            tree = DecisionTreeRegressorManual(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X, residuals)
            self.trees.append(tree)

            train_prediction += self.learning_rate * tree.predict(X)
            self.train_rmse_history.append(self._rmse(y, train_prediction))

            if X_val is not None:
                val_prediction += self.learning_rate * tree.predict(X_val)
                self.val_rmse_history.append(self._rmse(y_val, val_prediction))

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        prediction = np.full(len(X), self.initial_prediction)

        for tree in self.trees:
            prediction += self.learning_rate * tree.predict(X)

        return prediction

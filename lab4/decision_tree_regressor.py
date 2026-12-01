import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class DecisionTreeRegressorManual:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.root = self._grow_tree(X, y, depth=0)
        return self

    def _mse(self, y):
        return np.mean((y - np.mean(y)) ** 2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        parent_mse = self._mse(y)

        best_gain = 0
        best_feature = None
        best_threshold = None

        for feature in range(n_features):
            order = np.argsort(X[:, feature])
            values = X[order, feature]
            sorted_y = y[order]

            total_sum = np.sum(sorted_y)
            total_squared_sum = np.sum(sorted_y ** 2)
            left_sum = 0
            left_squared_sum = 0

            for i in range(n_samples - 1):
                left_sum += sorted_y[i]
                left_squared_sum += sorted_y[i] ** 2

                left_size = i + 1
                right_size = n_samples - left_size

                if values[i] == values[i + 1]:
                    continue
                if left_size < self.min_samples_leaf:
                    continue
                if right_size < self.min_samples_leaf:
                    continue

                right_sum = total_sum - left_sum
                right_squared_sum = total_squared_sum - left_squared_sum

                left_mse = left_squared_sum / left_size - (left_sum / left_size) ** 2
                right_mse = right_squared_sum / right_size - (right_sum / right_size) ** 2

                split_mse = (
                    left_size / n_samples * left_mse
                    + right_size / n_samples * right_mse
                )
                gain = parent_mse - split_mse

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = (values[i] + values[i + 1]) / 2

        return best_feature, best_threshold

    def _grow_tree(self, X, y, depth):
        stop = (
            len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or np.all(y == y[0])
        )

        if stop:
            return Node(value=np.mean(y))

        feature, threshold = self._best_split(X, y)

        if feature is None:
            return Node(value=np.mean(y))

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        left = self._grow_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._grow_tree(X[right_mask], y[right_mask], depth + 1)

        return Node(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right,
        )

    def _predict_one(self, x):
        node = self.root

        while not node.is_leaf():
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])

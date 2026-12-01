import numpy as np


class Node:
    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        probabilities=None,
    ):
        self.feature = feature              # номер признака
        self.threshold = threshold          # порог
        self.left = left
        self.right = right
        self.probabilities = probabilities  # вероятности классов

    def is_leaf(self):
        return self.probabilities is not None


class DecisionTreeClassifierManual:
    def __init__(
        self,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,  # для rf
        seed=67,            # для rf
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

        self.root = None
        self.classes_ = None
        self.class_to_index = None
        self.feature_importances_ = None
        self.rng = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if self.criterion not in ["gini", "entropy"]:
            raise ValueError("criterion должен быть gini или entropy")

        self.classes_ = np.sort(np.unique(y)) # для wine quality [3, 4, ..., 9]
        self.class_to_index = {
            class_value: i for i, class_value in enumerate(self.classes_)
        } # {3: 0, 4: 1, 5: 2, ...}
        self.feature_importances_ = np.zeros(X.shape[1])
        self.rng = np.random.default_rng(self.seed) # одинаковый seed - одинаковое дерево
        self.root = self._grow_tree(X, y, depth=0)

        # нормировка
        total_importance = self.feature_importances_.sum()
        if total_importance > 0:
            self.feature_importances_ /= total_importance

        return self

    def _counts(self, y):
        """считает количество объектов каждого класса"""

        return np.array([
            np.sum(y == class_value) for class_value in self.classes_
        ])

    def _impurity(self, counts):
        probabilities = counts / counts.sum() # вектор вероятностей классов

        if self.criterion == "gini":
            return 1 - np.sum(probabilities ** 2)

        probabilities = probabilities[probabilities > 0]
        return -np.sum(probabilities * np.log2(probabilities))

    def _feature_indices(self, n_features):
        if self.max_features is None:
            return np.arange(n_features) # обычное дерево использует все признаки

        if self.max_features == "sqrt":
            n_selected = max(1, int(np.sqrt(n_features)))
        elif isinstance(self.max_features, int):
            n_selected = max(1, min(self.max_features, n_features))
        else:
            raise ValueError("max_features должен быть None, sqrt или целым числом")

        # новое случайное подмножество для каждого split
        return self.rng.choice(n_features, size=n_selected, replace=False)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        parent_impurity = self._impurity(self._counts(y))

        best_gain = 0
        best_feature = None
        best_threshold = None

        feature_indices = self._feature_indices(n_features)

        for feature in feature_indices:
            # сортируем значения каждого признака потому что 
            # пороги находятся между соседними значениями
            order = np.argsort(X[:, feature])
            values = X[order, feature]
            sorted_y = y[order]

            left_counts = np.zeros(len(self.classes_), dtype=int)
            right_counts = self._counts(sorted_y)

            for i in range(n_samples - 1):

                # постепенно переносим объекты из правой части влево
                class_index = self.class_to_index[sorted_y[i]]
                left_counts[class_index] += 1
                right_counts[class_index] -= 1

                left_size = i + 1
                right_size = n_samples - left_size

                if values[i] == values[i + 1]:
                    continue # бессмысленный порог

                # не делаем сплит, если в одной из ветвей мало объектов
                if left_size < self.min_samples_leaf:
                    continue 
                if right_size < self.min_samples_leaf:
                    continue

                # смотрим качество сплита
                left_impurity = self._impurity(left_counts)
                right_impurity = self._impurity(right_counts)

                split_impurity = (
                    left_size / n_samples * left_impurity
                    + right_size / n_samples * right_impurity
                )
                gain = parent_impurity - split_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = (values[i] + values[i + 1]) / 2

        return best_feature, best_threshold, best_gain

    def _grow_tree(self, X, y, depth):
        counts = self._counts(y)

        stop = (
            len(np.unique(y)) == 1              # остался 1 класс
            or len(y) < self.min_samples_split  # недостаточно объектов для сплита
            or (self.max_depth is not None and depth >= self.max_depth) # макс глубина
        )

        if stop:
            return Node(probabilities=counts / counts.sum())

        feature, threshold, gain = self._best_split(X, y)

        if feature is None:
            return Node(probabilities=counts / counts.sum())

        # разделяем 2 ветви
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        self.feature_importances_[feature] += len(y) * gain

        left = self._grow_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._grow_tree(X[right_mask], y[right_mask], depth + 1)

        return Node(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right,
        )

    def _predict_proba_one(self, x):
        node = self.root

        # опускаемся до листа
        while not node.is_leaf():
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.probabilities

    def predict_proba(self, X):
        """возвращаем вероятности классов в листе"""

        X = np.asarray(X, dtype=float)
        return np.array([self._predict_proba_one(x) for x in X])

    def predict(self, X):
        """наиболее вероятный класс"""

        probabilities = self.predict_proba(X)
        class_indices = np.argmax(probabilities, axis=1)
        return self.classes_[class_indices]

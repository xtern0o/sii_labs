import numpy as np

from decision_tree import DecisionTreeClassifierManual


class RandomForestClassifierManual:
    def __init__(
        self,
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        seed=67,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

        self.trees = []
        self.classes_ = None
        self.class_to_index = None
        self.feature_importances_ = None
        self.oob_decision_function_ = None
        self.oob_mask_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if self.n_estimators < 1:
            raise ValueError("n_estimators должен быть больше 0")

        self.classes_ = np.sort(np.unique(y))
        self.class_to_index = {
            class_value: i for i, class_value in enumerate(self.classes_)
        }
        self.trees = []

        rng = np.random.default_rng(self.seed)
        n_samples = len(X)
        oob_probabilities = np.zeros((n_samples, len(self.classes_)))
        oob_counts = np.zeros(n_samples, dtype=int)

        for _ in range(self.n_estimators):
            # bootstrap: выбираем n объектов с возвращением
            bootstrap_idx = rng.choice(n_samples, size=n_samples, replace=True)
            oob_idx = np.setdiff1d(np.arange(n_samples), np.unique(bootstrap_idx))
            tree_seed = int(rng.integers(0, 2**32 - 1))

            tree = DecisionTreeClassifierManual(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=tree_seed,
            )
            tree.fit(X[bootstrap_idx], y[bootstrap_idx])
            self.trees.append(tree)

            if len(oob_idx) > 0:
                tree_probabilities = tree.predict_proba(X[oob_idx])

                for tree_index, class_value in enumerate(tree.classes_):
                    forest_index = self.class_to_index[class_value]
                    oob_probabilities[oob_idx, forest_index] += tree_probabilities[:, tree_index]

                oob_counts[oob_idx] += 1

        self.oob_mask_ = oob_counts > 0
        
        # таблица вероятностей (строки - объекты, столбцы - классы)
        self.oob_decision_function_ = np.full(
            (n_samples, len(self.classes_)),
            np.nan,
        )
        self.oob_decision_function_[self.oob_mask_] = oob_probabilities[self.oob_mask_] / oob_counts[self.oob_mask_, None]
        
        # усредняем importance всех деревьев
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.trees],
            axis=0,
        )

        total_importance = self.feature_importances_.sum()
        if total_importance > 0:
            self.feature_importances_ /= total_importance

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probabilities = np.zeros((len(X), len(self.classes_)))

        for tree in self.trees:
            tree_probabilities = tree.predict_proba(X)

            # в bootstrap отдельного дерева могут попасть не все классы
            for tree_index, class_value in enumerate(tree.classes_):
                forest_index = self.class_to_index[class_value]
                probabilities[:, forest_index] += tree_probabilities[:, tree_index]

        return probabilities / len(self.trees)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        class_indices = np.argmax(probabilities, axis=1)
        return self.classes_[class_indices]

    def oob_predict_proba(self):
        return self.oob_decision_function_[self.oob_mask_]

    def oob_predict(self):
        probabilities = self.oob_predict_proba()
        class_indices = np.argmax(probabilities, axis=1)
        return self.classes_[class_indices]

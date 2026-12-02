"""Pure-Python inference for an exported RandomForestRegressor."""
import json


class PurePythonRandomForest:
    def __init__(self, bundle):
        self.trees = bundle["trees"]
        self.feature_importances_ = bundle["feature_importances"]

    @classmethod
    def from_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
        return {
            "model": cls(bundle),
            "features": bundle["features"],
            "algorithm": bundle["algorithm"],
            "n_estimators": bundle["n_estimators"],
            "training_samples": bundle["training_samples"],
            "testing_samples": bundle["testing_samples"],
            "mae": bundle["mae"],
            "rmse": bundle["rmse"],
            "r2": bundle["r2"],
        }

    @staticmethod
    def _predict_tree(row, tree):
        node = 0
        left, right = tree["children_left"], tree["children_right"]
        features, thresholds, values = tree["feature"], tree["threshold"], tree["value"]
        while left[node] != -1:
            idx = features[node]
            node = left[node] if row[idx] <= thresholds[node] else right[node]
        return values[node]

    def predict(self, X):
        rows = X.values.tolist() if hasattr(X, "values") else X
        result = []
        for row in rows:
            row = [float(v) for v in row]
            tree_values = [self._predict_tree(
                row, tree) for tree in self.trees]
            result.append(sum(tree_values) / len(tree_values))
        return result

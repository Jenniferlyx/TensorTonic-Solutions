import numpy as np

def cart_regress(X_train: list, y_train: list, X_test: list, max_depth: int = 5, min_samples: int = 2) -> list:
    """
    Returns one regression prediction per test row.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)

    def find_best_split(X, y):
        n, d = X.shape
        # A regression tree predicts the mean target at each leaf.
        # Therefore, the MSE of a node equals the variance of its targets:
        # MSE = mean((y - y_pred)**2)
        #     = mean((y - mean(y))**2)
        #     = var(y)
        best_mse = np.var(y)
        best_split = None

        # Iterate over all featurs
        for j in range(d):
            # 取出第 j 个 feature 的所有不同取值，按照从小到大的顺序排列，作为候选切分点
            thresholds = np.unique(X[:, j])
            for t in thresholds[:-1]:
                left_mask = X[:, j] <= t
                right_mask = ~left_mask
                y_left = y[left_mask]
                y_right = y[right_mask]
                # MSE_split = n_L / n * MSE_L + n_R / n * MSE_R
                weighted_mse = len(y_left) / n * np.var(y_left) + len(y_right) / n * np.var(y_right)

                # Minimize MSE
                if weighted_mse < best_mse:
                    best_mse = weighted_mse
                    best_split = (j, t, left_mask)
                
        return best_split
    
    def build_tree(X, y, depth):
        if (
            depth >= max_depth
            or len(y) < min_samples
            or np.all(y == y[0])
        ):
            # 使用 MSE 作为损失函数时，平均值是最优的常数预测值
            return float(np.mean(y))

        # Find the split that minimizes weighted MSE
        split = find_best_split(X, y)

        # Stop if no split improves the current MSE
        if split is None:
            return float(np.mean(y))

        feature, threshold, left_mask = split
        right_mask = ~left_mask

        left_tree = build_tree(
            X[left_mask], y[left_mask], depth + 1
        )
        right_tree = build_tree(
            X[right_mask], y[right_mask], depth + 1
        )

        return (feature, threshold, left_tree, right_tree)

    def predict(tree, x):
        # Leaf node: return the predicted mean
        if not isinstance(tree, tuple):
            return tree

        feature, threshold, left_tree, right_tree = tree

        # Traverse the tree
        if x[feature] <= threshold:
            return predict(left_tree, x)
        else:
            return predict(right_tree, x)

    tree = build_tree(X_train, y_train, 0)
    return [predict(tree, x) for x in X_test]

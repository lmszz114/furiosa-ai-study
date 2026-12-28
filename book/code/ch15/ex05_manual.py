import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from xgboost import XGBClassifier

x, y = load_digits(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)
kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)

best_score, best_params = 0, None
for lr in (0.3, 0.1, 0.03):
    for depth in (2, 4, 6):
        model = XGBClassifier(learning_rate=lr, max_depth=depth, n_jobs=2)
        score = np.mean(cross_val_score(model, x_train, y_train, cv=kfold))
        print(f'learning_rate {lr:<5} max_depth {depth} : {score:.4f}')
        if score > best_score:
            best_score, best_params = score, (lr, depth)
print('가장 좋은 조합 :', best_params, round(best_score, 4))

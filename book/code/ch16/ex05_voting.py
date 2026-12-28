import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (
    RandomForestClassifier, StackingClassifier, VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

x, y = load_breast_cancer(return_X_y=True)
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

models = [
    ('logistic', make_pipeline(StandardScaler(), LogisticRegression())),
    ('knn', make_pipeline(StandardScaler(), KNeighborsClassifier())),
    ('forest', RandomForestClassifier(random_state=1)),
    ('xgb', XGBClassifier(random_state=1)),
]
total = models + [
    ('hard', VotingClassifier(models, voting='hard')),
    ('soft', VotingClassifier(models, voting='soft')),
    ('stacking', StackingClassifier(models, LogisticRegression(), cv=5)),
]
for name, model in total:
    scores = cross_val_score(model, x, y, cv=kfold)
    print(f'{name:<9} {np.mean(scores):.4f} (표준편차 {np.std(scores):.4f})')

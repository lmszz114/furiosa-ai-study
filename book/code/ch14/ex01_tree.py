from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

#1. 데이터
x, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)

#2. 모델 구성
model = DecisionTreeClassifier(max_depth=2, random_state=1)

#3. 훈련
model.fit(x_train, y_train)
names = ['꽃받침 길이', '꽃받침 너비', '꽃잎 길이', '꽃잎 너비']
print(export_text(model, feature_names=names))

#4. 평가, 예측
print('accuracy :', round(model.score(x_test, y_test), 4))
print('예측 :', model.predict([[5.0, 3.4, 1.5, 0.2]]))

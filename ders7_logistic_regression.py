"""
DERS 7 — LOGISTIC REGRESSION
Project: Iris Setosa vs Versicolor classification
Install: pip install scikit-learn matplotlib
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# 1. LOAD DATA
iris = load_iris()

# Keep only Setosa (0) and Versicolor (1), not Virginica (2).
selected = iris.target != 2

# Use petal length and petal width as our two features.
X = iris.data[selected, 2:4]
y = iris.target[selected]

print("Features:", iris.feature_names[2:4])
print("Classes:", iris.target_names[:2])
print("Samples:", len(X))
print("First five X values:\n", X[:5])
print("First five labels:", y[:5])

# 2. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain samples:", len(X_train))
print("Test samples:", len(X_test))

# 3. CREATE AND TRAIN THE MODEL
# Scaling helps features use comparable numerical ranges.
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

model.fit(X_train, y_train)
print("\nTraining completed!")

# 4. PREDICT CLASSES
y_pred = model.predict(X_test)

print("\nReal labels:     ", y_test[:10])
print("Predicted labels:", y_pred[:10])
print("Real names:     ", iris.target_names[y_test[:10]])
print("Predicted names:", iris.target_names[y_pred[:10]])

# 5. PREDICT PROBABILITIES
# predict() gives a class; predict_proba() gives estimated probabilities.
probabilities = model.predict_proba(X_test)

print("\nFirst five probability results:")
for i in range(5):
    print("Actual:", iris.target_names[y_test[i]])
    print("Setosa probability:", round(probabilities[i][0], 3))
    print("Versicolor probability:", round(probabilities[i][1], 3))
    print("Predicted:", iris.target_names[y_pred[i]])
    print("--------------------")

# The two class probabilities add up to approximately 1.

# 6. EVALUATE
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy:", round(accuracy, 3))
print("Accuracy (%):", round(accuracy * 100, 2), "%")
print("Confusion Matrix:\n", cm)

# For labels [0, 1], matrix layout is:
# [[True Negatives, False Positives],
#  [False Negatives, True Positives]]

# 7. PREDICT A NEW FLOWER
# Feature order: petal length, petal width
new_flower = [[1.5, 0.2]]

prediction = model.predict(new_flower)
probability = model.predict_proba(new_flower)

print("\nNew flower:", new_flower)
print("Predicted class:", iris.target_names[prediction[0]])
print("Class probabilities:", probability[0])

# 8. VISUALIZE THE DATA
for class_id, class_name in enumerate(iris.target_names[:2]):
    plt.scatter(
        X[y == class_id, 0],
        X[y == class_id, 1],
        label=class_name
    )

plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Iris: Setosa vs Versicolor")
plt.legend()
plt.show()

# ============================================================
# MINI CHALLENGES
# ============================================================

# Task 1: Change new_flower to [[4.5, 1.5]]. What is predicted?
# Task 2: Which class has the higher probability for your new flower?
# Task 3: Change test_size to 0.3. Compare train/test sample counts.
# Task 4: Compare accuracy with KNN (K=5) on the same split.
# Task 5: Explain predict() vs predict_proba() in your own words.

print("""
SUMMARY
LogisticRegression() -> creates a classification model
fit()                -> trains the model
predict()            -> predicts a class
predict_proba()      -> estimates class probabilities
accuracy_score()     -> evaluates accuracy

Despite its name, Logistic Regression is a classification algorithm.
""")

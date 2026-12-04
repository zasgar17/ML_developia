"""
DERS 5 — MODEL TRAINING AND EVALUATION
Install if needed: pip install scikit-learn

Workflow:
Load Data -> Split -> Train -> Predict -> Evaluate
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. LOAD DATA
iris = load_iris()
X = iris.data       # Features: flower measurements
y = iris.target     # Target: flower class

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Dataset size:", len(X))
print("First 5 rows:\n", X[:5])
print("First 5 labels:", y[:5])

# 2. TRAIN / TEST SPLIT
# 80% data is used for training; 20% is used for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAIN / TEST SPLIT")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 3. CREATE AND TRAIN MODEL
# Scaling is important for KNN because KNN uses distances.
# Pipeline learns the scaler from training data only.
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

model.fit(X_train, y_train)  # fit() = train the model
print("\nModel training completed!")

# 4. PREDICT
y_pred = model.predict(X_test)  # predict() = make predictions

print("\nFirst 10 real labels:     ", y_test[:10])
print("First 10 predicted labels:", y_pred[:10])
print("Real flower names:     ", iris.target_names[y_test[:10]])
print("Predicted flower names:", iris.target_names[y_pred[:10]])

# 5. EVALUATE
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy, 4))
print("Accuracy (%):", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 6. PREDICT A NEW FLOWER
# Feature order: sepal length, sepal width, petal length, petal width
new_flower = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(new_flower)
print("\nNew flower:", new_flower)
print("Predicted class:", iris.target_names[prediction[0]])

# 7. COMPARE DIFFERENT K VALUES
print("\nK VALUE COMPARISON")
for k in [1, 3, 5, 7, 9]:
    test_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )
    test_model.fit(X_train, y_train)
    prediction_for_k = test_model.predict(X_test)
    score = accuracy_score(y_test, prediction_for_k)
    print(f"K={k}: accuracy={score:.4f} ({score * 100:.2f}%)")

# ============================================================
# MINI CHALLENGE — STUDENTS COMPLETE THESE
# ============================================================

# Task 1: Change test_size from 0.2 to 0.3.
# How many training and testing samples do you get?

# Task 2: Change n_neighbors from 5 to 3.
# Train the model again and compare its accuracy.

# Task 3: Change the measurements in new_flower.
# Try: [[6.0, 2.8, 4.5, 1.5]]
# What class does the model predict?

# Task 4: In your own words, explain the difference between:
# y_test and y_pred.

# Task 5: If accuracy is 0.90 and there are 100 test samples,
# approximately how many predictions are correct?

print("""
LESSON SUMMARY
train_test_split() -> divides data into train and test sets
fit()              -> trains the model
predict()          -> makes predictions
accuracy_score()   -> calculates the accuracy
confusion_matrix() -> shows correct and incorrect class predictions

Remember:
Load Data -> Split -> Train -> Predict -> Evaluate
""")

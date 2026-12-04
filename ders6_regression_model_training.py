"""
DERS 6 — REGRESSION MODEL TRAINING AND EVALUATION
Machine Learning Module | Python + scikit-learn

Mövzu: Evin sahəsinə əsasən qiymət proqnozlaşdırılması.

Quraşdırma:
pip install scikit-learn matplotlib

Bu dərsdə:
1. Regression dataset-i hazırlayacağıq.
2. Train/Test Split edəcəyik.
3. Linear Regression modelini train edəcəyik.
4. Yeni ev üçün qiymət proqnozlaşdıracağıq.
5. MAE, MSE, RMSE və R2 ilə modeli qiymətləndirəcəyik.
6. Modelin proqnozlarını real qiymətlərlə müqayisə edəcəyik.
"""

# ============================================================
# PART 1 — IMPORT LIBRARIES
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ============================================================
# PART 2 — CREATE A SMALL DATASET
# ============================================================

# X = evin sahəsi (square meters)
# y = evin qiyməti (thousand AZN)

areas = [
    [45], [50], [55], [60], [65],
    [70], [75], [80], [85], [90],
    [95], [100], [105], [110], [115],
    [120], [125], [130], [135], [140]
]

prices = [
    72, 78, 85, 91, 98,
    105, 111, 119, 124, 132,
    138, 145, 151, 158, 164,
    171, 177, 185, 190, 198
]

X = areas
y = prices

# print("Number of houses:", len(X))
# print("First 5 areas:", X[:5])
# print("First 5 prices:", y[:5])

# ============================================================
# PART 3 — TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# print("\nTRAIN / TEST SPLIT")
# print("Training samples:", len(X_train))
# print("Testing samples:", len(X_test))

# # ============================================================
# # PART 4 — CREATE AND TRAIN LINEAR REGRESSION MODEL
# # ============================================================

model = LinearRegression()

# fit() learns the relationship between area and price
model.fit(X_train, y_train)

# print("\nMODEL TRAINED!")
# print("Slope (coefficient):", model.coef_[0])
# print("Intercept:", model.intercept_)

# # Model equation:
# # predicted price = intercept + slope * area

# # ============================================================
# # PART 5 — MAKE PREDICTIONS ON TEST DATA
# # ============================================================

y_pred = model.predict(X_test)

print("\nREAL vs PREDICTED PRICES")
for real_price, predicted_price in zip(y_test, y_pred):
    print(
        f"Real: {real_price:6.1f} thousand AZN | "
        f"Predicted: {predicted_price:6.1f} thousand AZN"
    )

# # ============================================================
# # PART 6 — EVALUATE THE REGRESSION MODEL
# # ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("MAE:", round(mae, 2), "thousand AZN")
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2), "thousand AZN")
print("R2 Score:", round(r2, 4))

# # MAE: mean absolute prediction error.
# # MSE: average squared prediction error.
# # RMSE: square root of MSE; same unit as target.
# # R2: how well the model explains variation in the target.
# # On a simple introductory example, closer to 1 is generally better.
# # R2 can be negative if the model performs worse than a mean baseline.

# # ============================================================
# # PART 7 — PREDICT A NEW HOUSE PRICE
# # ============================================================

new_house = [[113]]  # 100 square meters
predicted_price = model.predict(new_house)

print("\nNEW HOUSE")
print("Area:", new_house[0][0], "m2")
print("Predicted price:", round(predicted_price[0], 2), "thousand AZN")

# # ============================================================
# # PART 8 — VISUALIZE DATA AND REGRESSION LINE
# # ============================================================

# # Show the original data points and the learned regression line.
# # This helps us see how Linear Regression fits the data.

model_for_line = LinearRegression()
model_for_line.fit(X, y)

all_predictions = model_for_line.predict(X)

plt.scatter([row[0] for row in X], y, label="Actual house prices")
plt.plot([row[0] for row in X], all_predictions, label="Regression line")
plt.xlabel("Area (m2)")
plt.ylabel("Price (thousand AZN)")
plt.title("House Price Prediction — Linear Regression")
plt.legend()
plt.show()

# # ============================================================
# # PART 9 — MINI CHALLENGES
# # ============================================================

# # TASK 1:
# # Change test_size from 0.2 to 0.3.
# # Observe how the number of training and testing samples changes.

# # TASK 2:
# # Predict the price of a 75 m2 house and a 125 m2 house.
# # Use: model.predict([[75], [125]])

# # TASK 3:
# # Compare MAE and RMSE.
# # Which metric is easier to interpret in thousand AZN? Why?

# # TASK 4:
# # Change some values in the prices list.
# # Train the model again. How does the regression line change?

# # TASK 5:
# # Try predicting the price of a 250 m2 house.
# # Is this interpolation or extrapolation?
# # Why should we be careful with predictions far outside the training data?

# print("""
# LESSON WORKFLOW:
# Prepare Data -> Split -> Create Model -> fit() -> predict() -> Evaluate

# IMPORTANT:
# Linear Regression predicts a numerical value.
# KNN Classification predicts a class/category.
# """)

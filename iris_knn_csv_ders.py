"""
DƏRS 1 — IRIS DATASETİ İLƏ KNN
Mövzular:
- CSV faylından məlumat oxumaq
- Feature və label anlayışları
- KNN modelini yaratmaq
- fit() ilə modeli öyrətmək
- predict() ilə yeni çiçəyin növünü təxmin etmək

QEYD:
IRIS.csv faylını bu Python faylı ilə EYNİ qovluğa yerləşdirin.

Lazım olan kitabxanalar:
python -m pip install pandas scikit-learn
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# 1. CSV FAYLINDAN MƏLUMATLARI OXUYURUQ
# ============================================================

# Bu kod IRIS.csv faylının hazırkı .py faylı ilə eyni qovluqda
# olduğunu nəzərdə tutur.
csv_path = Path(__file__).with_name("IRIS.csv")

data = pd.read_csv(csv_path)

# print("İlk 5 sətir:")
# print(data.head())

# print("\nDatasetdəki sütunlar:")
# print(data.columns.tolist())

# print("\nDatasetdəki sətir sayı:", len(data))


# ============================================================
# 2. FEATURE VƏ LABEL-LƏRİ AYIRIRIQ
# ============================================================

# Feature-lər çiçəyi təsvir edən ölçülərdir.
# X böyük hərfi ənənəvi olaraq giriş məlumatları üçün istifadə olunur.
X = data[
    ["sepal_length", "sepal_width", "petal_length", "petal_width"]
]

# Label çiçəyin növüdür. Model bunu təxmin etməyi öyrənəcək.
y = data["species"]

# print("\nFeature nümunəsi:")
# print(X.head(3))

# print("\nLabel nümunəsi:")
# print(y.head(3))


# ============================================================
# 3. MƏLUMATLARI TRAIN VƏ TEST HİSSƏLƏRİNƏ BÖLÜRÜK
# ============================================================

# Train hissəsi modeli öyrətmək, test hissəsi isə onu yoxlamaq üçündür.
# Datasetin 80%-i öyrənmə, 20%-i yoxlama üçün ayrılır.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# print("\nTrain nümunələrinin sayı:", len(X_train))
# print("Test nümunələrinin sayı:", len(X_test))


# ============================================================
# 4. KNN MODELİNİ YARADIRIQ VƏ ÖYRƏDİRİK
# ============================================================

# n_neighbors=3 o deməkdir ki, model yeni çiçəyə ən yaxın
# 3 nümunəyə baxaraq onun növünü müəyyən edəcək.
model = KNeighborsClassifier(n_neighbors=3)

# Modelə feature-ləri və onların düzgün növlərini göstəririk.
model.fit(X_train, y_train)

print("\nKNN modeli öyrədildi!")


# ============================================================
# 5. MODELİN NƏTİCƏSİNİ TEST EDİRİK
# ============================================================

# Test məlumatlarının növünü modeldən təxmin etməsini istəyirik.
y_pred = model.predict(X_test)

# Accuracy modelin neçə test nümunəsini düzgün təsnif etdiyini göstərir.
accuracy = accuracy_score(y_test, y_pred)

print("\nTest nəticələri:")
print("Düzgün təxmin faizi (accuracy):", round(accuracy * 100, 2), "%")


# ============================================================
# 6. YENİ ÇİÇƏYİN NÖVÜNÜ TƏXMİN EDİRİK
# ============================================================

# Aşağıdakı ölçülər nümunə üçündür:
# sepal_length, sepal_width, petal_length, petal_width
new_flower = pd.DataFrame([{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}])

prediction = model.predict(new_flower)

print("\nYeni çiçəyin ölçüləri:")
print("Sepal length: 5.1")
print("Sepal width: 3.5")
print("Petal length: 1.4")
print("Petal width: 0.2")

print("\nModelin təxmini:", prediction[0])


# ============================================================
# 7. ŞAGİRDLƏR ÜÇÜN DÜŞÜNMƏ SUALLARI
# ============================================================

# 1. X hansı məlumatları saxlayır?
# 2. y nəyi göstərir?
# 3. n_neighbors=3 əvəzinə 5 yazsaq, nə dəyişər?
# 4. model.fit() nə edir?
# 5. model.predict() nə edir?
# 6. CSV faylının adını səhv yazsaq, nə baş verər?

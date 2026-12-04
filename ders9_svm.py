"""
DƏRS 9 — SUPPORT VECTOR MACHINE (SVM)
Machine Learning Module | Python + scikit-learn

Mövzu: SVM ilə iki sinfin ayrılması.

Quraşdırma:
    pip install scikit-learn matplotlib numpy

Bu dərsdə:
1. SVM-in Classification alqoritmi olduğunu öyrənəcəyik.
2. Hyperplane, margin və support vectors anlayışlarını başa düşəcəyik.
3. Linear SVM modelini train edəcəyik.
4. Yeni nümunənin sinfini proqnozlaşdıracağıq.
5. Decision boundary qrafikini quracağıq.
6. Linear və RBF kernel anlayışlarına giriş edəcəyik.
"""

# ============================================================
# PART 1 — IMPORT LIBRARIES
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


# ============================================================
# PART 2 — SVM NƏDİR?
# ============================================================

"""
Support Vector Machine (SVM) — əsasən Classification üçün istifadə
olunan Supervised Learning alqoritmidir.

SVM-in məqsədi sinifləri ayıran qərar sərhədini (decision boundary)
elə qurmaqdır ki, siniflərə ən yaxın nöqtələrə qədər olan məsafə
mümkün qədər böyük olsun.

Əsas anlayışlar:

1. Hyperplane:
   Sinifləri ayıran qərar sərhədidir.
   2 ölçülü qrafikdə bu, düz xətt kimi görünür.

2. Margin:
   Hyperplane ilə ona ən yaxın nümunələr arasındakı məsafədir.
   SVM bu margin-i mümkün qədər böyük etməyə çalışır.

3. Support Vectors:
   Qərar sərhədinə ən yaxın olan və sərhədin mövqeyinə təsir edən
   nümunələrdir.

Yadda saxla:
SVM = sinifləri ayıran sərhəd + mümkün qədər böyük margin.
"""


# ============================================================
# PART 3 — CREATE A SIMPLE DATASET
# ============================================================

"""
İki sinifli süni dataset yaradırıq.

X — iki feature:
    Feature 1
    Feature 2

y — target:
    0 və 1 sinifləri

Bu, Classification problemidir, çünki model ədədi qiymət yox,
sinif etiketi proqnozlaşdırır.
"""

X, y = make_blobs(
    n_samples=100,
    centers=2,
    n_features=2,
    cluster_std=1.25,
    random_state=42
)

print("TOTAL SAMPLES:", len(X))
print("FEATURES:", X.shape[1])
print("CLASSES:", np.unique(y))


# ============================================================
# PART 4 — VISUALIZE THE DATA BEFORE TRAINING
# ============================================================

"""
Hər nöqtə bir nümunəni göstərir.
Rəng isə nümunənin hansı sinfə aid olduğunu göstərir.

Model hələ qurulmayıb. Sadəcə dataya baxırıq.
"""

plt.figure(figsize=(8, 5))

plt.scatter(
    X[y == 0, 0],
    X[y == 0, 1],
    label="Class 0"
)

plt.scatter(
    X[y == 1, 0],
    X[y == 1, 1],
    label="Class 1"
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM — Dataset Before Training")
plt.legend()
plt.grid(alpha=0.2)
plt.show()


# ============================================================
# PART 5 — TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAIN / TEST SPLIT")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# PART 6 — FEATURE SCALING
# ============================================================

"""
SVM feature-lərin ölçüsünə həssas ola bilər.
Məsələn, bir feature 0–1, digəri 0–10000 aralığındadırsa,
böyük rəqəmli feature məsafəyə daha çox təsir edə bilər.

StandardScaler feature-ləri müqayisə edilə bilən miqyasa gətirir.

Əvvəlcə scaler yalnız train datasında fit edilir.
Sonra həm train, həm də test datasına transform tətbiq olunur.
"""

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# PART 7 — CREATE AND TRAIN THE SVM MODEL
# ============================================================

"""
SVC — Support Vector Classification modelidir.

kernel="linear":
    Sinifləri düz xətt / xətti hyperplane ilə ayırmağa çalışır.

C:
    Modelin səhvlərə nə qədər sərt yanaşdığını idarə edir.
    Daha böyük C train nümunələrini səhvsiz ayırmağa daha çox çalışır.
    Çox böyük C overfitting riskini artıra bilər.

fit(X, y):
    Modeli train edir.
"""

model = SVC(kernel="linear", C=1.0)

model.fit(X_train_scaled, y_train)

print("\nMODEL TRAINED!")
print("Kernel:", model.kernel)
print("C:", model.C)
print("Number of support vectors:", len(model.support_vectors_))


# ============================================================
# PART 8 — PREDICT AND EVALUATE
# ============================================================

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nREAL vs PREDICTED")
for real_label, predicted_label in zip(y_test[:10], y_pred[:10]):
    print("Real:", real_label, "| Predicted:", predicted_label)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy, 3))
print("Accuracy (%):", round(accuracy * 100, 2), "%")
print("Confusion Matrix:\n", cm)

"""
Accuracy:
Test nümunələrinin neçə faizinin düzgün təsnif edildiyini göstərir.

Confusion Matrix:
Düzgün və səhv proqnozların sayını göstərir.
"""


# ============================================================
# PART 9 — PREDICT A NEW SAMPLE
# ============================================================

# İki feature-in sırası: [Feature 1, Feature 2]
new_sample = [[-2.0, 3.0]]

new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)

print("\nNEW SAMPLE:", new_sample)
print("Predicted class:", prediction[0])


# ============================================================
# PART 10 — VISUALIZE DECISION BOUNDARY, MARGIN AND SUPPORT VECTORS
# ============================================================

"""
Bu qrafikdə:
- Rəngli nöqtələr: train nümunələri.
- Aradakı xətt: decision boundary / hyperplane.
- İki kənar xətt: margin sərhədləri.
- Qara dairə ilə işarələnən nöqtələr: support vectors.

Support vectors qərar sərhədinin harada yerləşməsinə
birbaşa təsir edən ən yaxın nümunələrdir.
"""

x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]
decision_values = model.decision_function(grid).reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(
    xx, yy,
    model.predict(grid).reshape(xx.shape),
    alpha=0.15,
    levels=1
)

plt.contour(
    xx, yy, decision_values,
    levels=[-1, 0, 1],
    linestyles=["--", "-", "--"]
)

plt.scatter(
    X_train_scaled[y_train == 0, 0],
    X_train_scaled[y_train == 0, 1],
    label="Class 0"
)

plt.scatter(
    X_train_scaled[y_train == 1, 0],
    X_train_scaled[y_train == 1, 1],
    label="Class 1"
)

plt.scatter(
    model.support_vectors_[:, 0],
    model.support_vectors_[:, 1],
    s=150,
    facecolors="none",
    edgecolors="black",
    linewidths=1.5,
    label="Support vectors"
)

plt.xlabel("Scaled Feature 1")
plt.ylabel("Scaled Feature 2")
plt.title("SVM — Decision Boundary, Margin and Support Vectors")
plt.legend()
plt.grid(alpha=0.2)
plt.show()


# ============================================================
# PART 11 — KERNEL: LINEAR vs RBF
# ============================================================

"""
Bütün dataları düz xətt ilə ayırmaq mümkün deyil.

Kernel SVM-ə daha mürəkkəb sərhədlər qurmağa kömək edir.

Əsas kernel nümunələri:

1. Linear:
   Düz xətti qərar sərhədi qurur.
   Data təxminən xətti ayrılırsa faydalı ola bilər.

2. RBF (Radial Basis Function):
   Əyri və daha mürəkkəb sərhədlər qura bilər.
   Xətti olmayan əlaqələrdə istifadə oluna bilər.

Kernel trick:
   Data-nı açıq şəkildə çox yüksək ölçüyə çevirmədən,
   daha mürəkkəb ayrılmanı hesablamağa imkan verir.

Bu dərsdə əsas diqqət Linear SVM üzərindədir.
"""

linear_model = SVC(kernel="linear", C=1.0)
rbf_model = SVC(kernel="rbf", C=1.0, gamma="scale")

linear_model.fit(X_train_scaled, y_train)
rbf_model.fit(X_train_scaled, y_train)

print("\nKERNEL COMPARISON")
print("Linear accuracy:", round(
    accuracy_score(y_test, linear_model.predict(X_test_scaled)), 3
))
print("RBF accuracy:", round(
    accuracy_score(y_test, rbf_model.predict(X_test_scaled)), 3
))

"""
Qeyd:
Bu kiçik nümunədə hansı kernel-in daha yaxşı nəticə verməsi
dataset-dən asılıdır. RBF həmişə Linear-dan üstün deyil.
"""


# ============================================================
# PART 12 — MINI CHALLENGES
# ============================================================

"""
TASK 1:
kernel="linear" əvəzinə kernel="rbf" yaz.
Accuracy necə dəyişdi?

TASK 2:
C=1.0 əvəzinə C=0.1 və C=10 yaz.
Nəticələri müqayisə et.

TASK 3:
new_sample dəyərini dəyiş və fərqli nöqtələr üçün sinfi yoxla.

TASK 4:
Support vector-lərin sayı ilə ümumi train nümunələrinin sayını müqayisə et.
Support vector-lər bütün nümunələrdirmi?

TASK 5:
Qrafikdə decision boundary və margin xətlərini tap.
Support vector-lər hansı nöqtələrdir?

TASK 6:
SVM ilə Logistic Regression arasındakı əsas fərqi öz sözlərinlə izah et.
"""


# ============================================================
# PART 13 — HOMEWORK
# ============================================================

"""
HOMEWORK — HW9

TASK 1 — ANLAYIŞLAR
Aşağıdakı terminləri 1-2 cümlə ilə izah et:
1. SVM
2. Hyperplane
3. Margin
4. Support Vector
5. Kernel
6. C parameter

TASK 2 — CLASSIFICATION, YOXSA REGRESSION?
SVM bu dərsdə hansı problem növü üçün istifadə olunur?
Nəticənin niyə Classification olduğunu izah et.

TASK 3 — KODLA TƏCRÜBƏ
1. kernel="linear" və kernel="rbf" nəticələrini müqayisə et.
2. C dəyərini 0.1, 1 və 10 et.
3. Hər modelin accuracy nəticəsini qeyd et.

TASK 4 — QRAFİKİ OXU
Qrafikdə:
- Decision boundary hansıdır?
- Margin xətləri hansılardır?
- Support vector-lər hansılardır?
- Yeni nöqtənin sinfi necə müəyyən edilir?

TASK 5 — DÜŞÜNDÜRÜCÜ SUAL
Niyə SVM sadəcə iki sinfi ayıran istənilən xətti seçmir?
Margin-in böyük olması nə üçün faydalı ola bilər?
"""


# ============================================================
# PART 14 — LESSON SUMMARY
# ============================================================

print("""
LESSON SUMMARY

SVC(kernel="linear") -> Linear SVM classification model
fit(X, y)             -> modelin train edilməsi
predict()             -> sinfin proqnozlaşdırılması
support_vectors_      -> support vector nümunələri
decision_function()  -> qərar sərhədinə görə score
accuracy_score()      -> düzgün proqnozların faizi

YADDA SAXLA:
SVM = sinifləri ayıran hyperplane + maksimum margin.

NÖVBƏTİ ADDIM:
SVM-i Logistic Regression və Naive Bayes ilə müqayisə etmək.
""")

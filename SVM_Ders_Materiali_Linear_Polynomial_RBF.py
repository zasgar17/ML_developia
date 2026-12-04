"""
SVM DƏRS MATERİALI — LINEAR, POLYNOMIAL, RBF
Quraşdırma: pip install numpy matplotlib scikit-learn

Məqsəd: Şagird parametrləri özü seçsin, dəyişsin və nəticəni izah etsin.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


def run_experiment(X, y, model, title):
    """Train/test nəticələrini və qərar sərhədini göstərir."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print("\\n", title)
    print("Train accuracy:", round(accuracy_score(y_train, train_pred), 3))
    print("Test accuracy: ", round(accuracy_score(y_test, test_pred), 3))
    print("Confusion matrix:\\n", confusion_matrix(y_test, test_pred))

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 5))
    plt.contourf(xx, yy, zz, alpha=0.18)
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train,
                edgecolors="black", s=35, label="Train")
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test,
                marker="x", s=50, label="Test")

    svc = model[-1]
    # SVC.support_vectors_ artıq StandardScaler tətbiq olunmuş koordinatlardadır.
    support_vectors = svc.support_vectors_
    plt.scatter(support_vectors[:, 0], support_vectors[:, 1],
                s=140, facecolors="none", edgecolors="red",
                linewidths=1.5, label="Support vectors")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()
    return model


# # ============================================================
# # TASK A — LINEAR KERNEL
# # ============================================================
"""
Linear kernel düz xəttlə ayrıla bilən siniflər üçün başlanğıc seçimidir.

Şagirdin özü dəyişir:
    LINEAR_C = 0.01, 0.1, 1, 10, 1000

Araşdır:
- C kiçik olduqda model səhvlərə daha çox icazə verirmi?
- C böyük olduqda train nəticəsi necə dəyişir?
- Train və test nəticələri arasında fərq yaranırmı?
- Niyə bu datada düz xətt uyğun ola bilər?
"""
# X_linear, y_linear = make_blobs(n_samples=240, centers=2, n_features=2,
#                                 cluster_std=1.15, random_state=42)
# LINEAR_C = 1.0  # ŞAGİRD BU DƏYƏRİ ÖZÜ SEÇİR
# linear_model = make_pipeline(StandardScaler(),
#                               SVC(kernel="linear", C=LINEAR_C))
# run_experiment(X_linear, y_linear, linear_model,
#                f"LINEAR KERNEL — C={LINEAR_C}")


# ============================================================
# TASK B — POLYNOMIAL KERNEL
# ============================================================
"""
Polynomial kernel daha mürəkkəb, əyri sərhədlər qura bilər.

Şagirdin özü dəyişir:
    POLY_DEGREE = 2, 3, 5
    POLY_C = 0.1, 1, 10
    POLY_GAMMA = "scale", 0.1, 1
    POLY_COEF0 = 0, 1

Degree polinomun dərəcəsidir:
- 2: kvadratik
- 3: kubik
- 5: daha yüksək dərəcəli polinom

Araşdır:
- Degree artdıqca sərhəd necə dəyişir?
- Daha yüksək degree həmişə daha yaxşı nəticə verirmi?
- C və gamma dəyişəndə nə baş verir?
"""
# X_poly, y_poly = make_moons(n_samples=260, noise=0.22, random_state=42)
# POLY_DEGREE = 6        # ŞAGİRD SEÇİR
# POLY_C = 5.0           # ŞAGİRD SEÇİR
# POLY_GAMMA = "scale"   # ŞAGİRD SEÇİR
# POLY_COEF0 = 1.0       # ŞAGİRD SEÇİR

# poly_model = make_pipeline(
#     StandardScaler(),
#     SVC(kernel="poly", degree=POLY_DEGREE, C=POLY_C,
#         gamma=POLY_GAMMA, coef0=POLY_COEF0)
# )
# run_experiment(X_poly, y_poly, poly_model,
#                f"POLYNOMIAL — degree={POLY_DEGREE}, C={POLY_C}")


# ============================================================
# TASK C — RBF KERNEL
# ============================================================
"""
RBF qeyri-xətti, məsələn dairəvi quruluşlu sinifləri ayırmaq üçün uyğundur.

Şagirdin özü dəyişir:
    RBF_C = 0.1, 1, 10, 100
    RBF_GAMMA = 0.001, 0.01, 0.1, 1, 10

Gamma:
- Aşağı gamma: daha hamar və sadə sərhəd; çox aşağı olsa underfitting riski.
- Yüksək gamma: daha lokal və mürəkkəb sərhəd; çox yüksək olsa overfitting riski.

C:
- Aşağı C: səhvlərə daha çox tolerantlıq; underfitting riski.
- Yüksək C: səhvləri azaltmağa sərt cəhd; overfitting riski.

Hər dəfə yalnız bir parametr dəyiş və nəticəni qeyd et.
"""
X_rbf, y_rbf = make_circles(n_samples=300, factor=0.5,
                            noise=0.5, random_state=42)
RBF_C = 1.0       # ŞAGİRD SEÇİR
RBF_GAMMA = 1.0   # ŞAGİRD SEÇİR

rbf_model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=RBF_C, gamma=RBF_GAMMA))
run_experiment(X_rbf, y_rbf, rbf_model,
               f"RBF — C={RBF_C}, gamma={RBF_GAMMA}")


# ============================================================
# TASK D — PARAMETRLƏRİ ÖZÜ SEÇ VƏ MÜQAYİSƏ ET
# ============================================================
"""
GridSearchCV train datasının daxilində 5-fold cross-validation edir.
Şagird PARAM_GRID siyahılarını özü genişləndirə və ya daralda bilər.
Yekun test datası yalnız model seçildikdən sonra qiymətləndirmə üçündür.
"""
# X_train, X_test, y_train, y_test = train_test_split(
#     X_rbf, y_rbf, test_size=0.25, random_state=42, stratify=y_rbf
# )
# pipeline = make_pipeline(StandardScaler(), SVC(kernel="rbf"))

# PARAM_GRID = {
#     "svc__C": [0.1, 1, 10, 100],            # ŞAGİRD DƏYİŞİR
#     "svc__gamma": [0.001, 0.01, 0.1, 1, 10] # ŞAGİRD DƏYİŞİR
# }
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# search = GridSearchCV(pipeline, PARAM_GRID, scoring="accuracy", cv=cv)
# search.fit(X_train, y_train)

# print("\\nPARAMETER SEARCH")
# print("Best parameters:", search.best_params_)
# print("Best CV accuracy:", round(search.best_score_, 3))
# print("Final test accuracy:", round(search.score(X_test, y_test), 3))


# ============================================================
# TASK E — SIGMOID (ƏLAVƏ)
# ============================================================
"""
Sigmoid kernel-in adını nəzəriyyədə qeyd etmisiniz.
İstəsən əlavə təcrübə:

"""
# sigmoid_model = make_pipeline(
#     StandardScaler(),
#     SVC(kernel="sigmoid", C=1, gamma="scale", coef0=0)
# )
# run_experiment(X_poly, y_poly, sigmoid_model, "SIGMOID")

# ============================================================
# ŞAGİRDLƏR ÜÇÜN TƏCRÜBƏ HESABATI
# ============================================================
"""
Hər kernel üçün cədvəl qur:
Kernel | Parametr | Köhnə dəyər | Yeni dəyər | Train accuracy |
Test accuracy | Qrafikdə dəyişiklik | Nəticə barədə izah

1. Linear: C-ni 0.01-dən 1000-ə qədər dəyiş.
2. Polynomial: degree=2, 3, 5 müqayisə et; sonra C-ni dəyiş.
3. RBF: gamma və C dəyərlərini ayrı-ayrılıqda yoxla.
4. Hər üç kernel-in hansı data quruluşunda daha münasib olduğunu əsaslandır.
5. Təkcə train accuracy-yə əsasən model seçməyin niyə düzgün olmadığını izah et.

YADDA SAXLA:
SVC — Classification, SVR — Regression.
Linear, Polynomial, RBF, Sigmoid — kernel seçimləridir.
C — səhvlərə tolerantlıq/regularization gücünü idarə edir.
Gamma — kernel-in təsir sahəsinə təsir edir.
Degree — Polynomial kernel-in dərəcəsidir.
"""
print("\\nSVM practical lesson completed.")

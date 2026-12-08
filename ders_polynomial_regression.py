"""
POLYNOMIAL REGRESSION DƏRSİ

Quraşdırma
    python -m pip install numpy matplotlib "scikit-learn>=1.1"
İşə salmaq
    python ders_polynomial_regression.py

Məqsəd
    Həqiqi verilənlərdə müxtəlif dərəcələri müqayisə et, model seçimini
    əsaslandır və yeni məlumatda proqnoz xətasını şərh et.

Nəzəriyyə
    1-ci dərəcə   y_hat = b0 + b1*x
    2-ci dərəcə   y_hat = b0 + b1*x + b2*x²
    3-cü dərəcə   y_hat = b0 + b1*x + b2*x² + b3*x³
    PolynomialFeatures yeni giriş sütunlarını yaradır. LinearRegression
    b əmsallarını öyrənir. Dərəcə artdıqca əyri daha elastik olur.

Verilənlər
    442 nəfərin müşahidəsi. Giriş olaraq başlanğıc BMI göstəricisindən,
    hədəf olaraq bir il sonrakı xəstəlik irəliləyişi ölçüsündən istifadə
    edirik. Tək giriş seçirik ki, modeli 2D qrafikdə görə bilək.
    Mənbə https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ŞAGİRD BURANI DƏYİŞƏ BİLƏR
DEGREES = (1, 2, 3, 8)  # 1 düz xəttdir. 12 əlavə edib əyrinin uclarına bax.
FEATURE_NAME = "age"    # "bp" (qan təzyiqi) və ya "age" (yaş) ilə müqayisə et.
TEST_SIZE = 0.25        # 0.20 və 0.35 sına. Təlim və test ölçüləri dəyişir.
RANDOM_STATE = 42       # 7 və 21 sına. Bölünmə dəyişəndə nəticə necə dəyişir?
CV_FOLDS = 5           # 3 ilə müqayisə et. Hər yoxlama hissəsinin ölçüsü dəyişir.


def main():
    # 1. Hazır verilənlər dəstini yüklə. X ikiölçülü, y birölçülü massivdir.
    dataset = load_diabetes(scaled=False)
    column = dataset.feature_names.index(FEATURE_NAME)
    X = dataset.data[:, [column]]
    y = dataset.target

    # 2. Bütün dərəcələr üçün eyni təlim və test bölgüsündən istifadə et.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"Giriş: {FEATURE_NAME} | Təlim: {len(y_train)} | Test: {len(y_test)}")
    print(f"{'Dərəcə':>6} {'Təlim MAE':>12} {'CV MAE ort.':>13} {'CV MAE std.':>13}")

    # Əyriləri təlimdə müşahidə olunan giriş aralığında çək.
    x_grid = np.linspace(X_train.min(), X_train.max(), 400).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X_train[:, 0], y_train, s=16, alpha=0.3, color="gray", label="Təlim")

    results = {}
    for degree in DEGREES:
        # 3. Əvvəl x-i standartlaşdır, sonra qüvvətlərini yarat və əmsalları öyrən.
        # Pipeline hər CV bölməsində bu addımları yalnız onun təlim hissəsində
        # öyrənir. include_bias=False çünki model b0 əmsalını özü hesablayır.
        model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=degree, include_bias=False),
            LinearRegression(),
        )

        # 4. Dərəcəni təlim məlumatındakı çarpaz yoxlama (CV) ilə müqayisə et.
        # scikit-learn mənfi MAE qaytarır. İşarəni dəyişib xətanı göstəririk.
        cv_errors = -cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
        )
        model.fit(X_train, y_train)
        train_mae = mean_absolute_error(y_train, model.predict(X_train))
        cv_mae = cv_errors.mean()
        results[degree] = (cv_mae, model)
        print(f"{degree:>6} {train_mae:>12.2f} {cv_mae:>13.2f} {cv_errors.std():>13.2f}")
        ax.plot(x_grid[:, 0], model.predict(x_grid), lw=2, label=f"Dərəcə {degree}")

    # 5. Ən aşağı CV MAE-yə görə seç. Bərabərlikdə kiçik dərəcəyə üstünlük ver.
    best_degree = min(results, key=lambda degree: (results[degree][0], degree))
    best_model = results[best_degree][1]
    test_predictions = best_model.predict(X_test)
    print(f"CV üzrə seçilən dərəcə: {best_degree}")
    print(f"Seçilən modelin test MAE-si: {mean_absolute_error(y_test, test_predictions):.2f}")
    print(f"Seçilən modelin test R²-si: {r2_score(y_test, test_predictions):.3f}")

    ax.scatter(X_test[:, 0], y_test, s=20, alpha=0.5, color="black", marker="x", label="Test")
    feature_labels = {"bmi": "BMI", "bp": "Qan təzyiqi", "age": "Yaş"}
    ax.set_xlabel(feature_labels.get(FEATURE_NAME, FEATURE_NAME))
    ax.set_ylabel("Bir il sonrakı xəstəlik irəliləyişi göstəricisi")
    ax.set_title("Polynomial Regression – fərqli dərəcələrin müqayisəsi")
    ax.legend()
    fig.tight_layout()
    plt.show()


# ŞAGİRD ÜÇÜN TƏCRÜBƏLƏR
# 1. Digər parametrlərə toxunmadan DEGREES siyahısına 12 əlavə et.
#    Təlim MAE azalanda CV MAE artırmı? Əyrinin uclarında nə dəyişir?
# 2. Dərəcələri sabit saxla və FEATURE_NAME parametrini "bp", sonra "age" et.
#    Eyni bölgüdə hansı girişin CV MAE-si daha aşağıdır?
# 3. FEATURE_NAME = "bmi" seç. RANDOM_STATE-i dəyiş və nəticələri qeyd et.
#    Fərqli bölgülər eyni dərəcəni seçirmi?
# 4. TEST_SIZE və CV_FOLDS parametrlərini ayrı-ayrılıqda dəyiş.
#    Hər dəfə hansı rəqəmi dəyişdirdiyini və nəticəyə təsirini izah et.
#
# MAE proqnozun müşahidə olunan dəyərdən orta mütləq fərqidir.
# CV sütununda ortalama və bölgülər üzrə standart kənarlaşma görünür.
# R² = 1 mükəmməl proqnozdur. R² = 0 test ortalaması səviyyəsidir.
# Mənfi R² bu müqayisə səviyyəsindən zəif proqnozu göstərir.
# Təcrübələrdə model seçimini CV-yə əsaslandır. Test yekun qiymətləndirmə üçündür.

if __name__ == "__main__":
    main()

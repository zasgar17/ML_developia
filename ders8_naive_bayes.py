"""
DƏRS 8 — NAIVE BAYES
Machine Learning Module | Python + scikit-learn

Layihə: Iris Setosa vs Versicolor təsnifatı

Quraşdırma:
    pip install scikit-learn matplotlib

Bu dərsdə:
1. Naive Bayes alqoritminin məntiqini öyrənəcəyik.
2. Bayes teoreminin nə üçün istifadə olunduğunu anlayacağıq.
3. GaussianNB modelini yaradıb train edəcəyik.
4. Yeni çiçəyin sinfini və ehtimallarını proqnozlaşdıracağıq.
5. Accuracy və Confusion Matrix ilə modeli qiymətləndirəcəyik.
6. Naive Bayes-i əvvəlki Logistic Regression dərsi ilə müqayisə edəcəyik.

Qeyd:
Bu dərs əvvəlki Logistic Regression dərsindəki Iris dataset-i və
eyni iki sinfi (Setosa və Versicolor) istifadə edir.
"""

# ============================================================
# PART 1 — IMPORT LIBRARIES
# ============================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt


# ============================================================
# PART 2 — NAIVE BAYES NƏDİR?
# ============================================================

"""
Naive Bayes — ehtimallardan istifadə edərək nümunənin hansı sinfə
aid olduğunu müəyyən edən Supervised Learning Classification alqoritmidir.

Məsələn:
- E-mail spamdır, yoxsa normal?
- Mesaj pozitivdir, yoxsa neqativ?
- Çiçək Setosa-dır, yoxsa Versicolor?
- Əməliyyat şübhəlidir, yoxsa normal?

Model hər sinif üçün ehtimal hesablayır və adətən ehtimalı daha yüksək
olan sinfi seçir.

"Naive" (sadəlövh) adlanmasının səbəbi:
Model feature-lərin bir-birindən şərti olaraq müstəqil olduğunu
fərz edir. Real həyatda bu fərziyyə həmişə tam doğru olmaya bilər,
amma alqoritm bir çox məsələdə faydalı nəticə verir.

Bayes teoremi:
P(Class | Features) =
    P(Features | Class) * P(Class) / P(Features)

Sadə dillə:
- P(Class): həmin sinfin ilkin ehtimalı (Prior).
- P(Features | Class): bu feature-lərin həmin sinifdə görünmə ehtimalı
  (Likelihood).
- P(Class | Features): feature-ləri gördükdən sonra sinfin ehtimalı
  (Posterior).

Model yeni nümunəyə baxır, siniflər üzrə ehtimalları hesablayır
və ən yüksək ehtimallı sinfi seçir.
"""


# ============================================================
# PART 3 — LOAD DATASET
# ============================================================

iris = load_iris()

# Yalnız Setosa (0) və Versicolor (1) siniflərini götürürük.
# Virginica (2) bu nümunəyə daxil edilmir.
selected = iris.target != 2

# Əvvəlki Logistic Regression dərsi ilə eyni feature-lər:
# petal length və petal width.
X = iris.data[selected, 2:4]
y = iris.target[selected]

class_names = iris.target_names[:2]

print("FEATURES:", iris.feature_names[2:4])
print("CLASSES:", class_names)
print("TOTAL SAMPLES:", len(X))
print("\nFirst five X values:\n", X[:5])
print("First five labels:", y[:5])


# ============================================================
# PART 4 — TRAIN / TEST SPLIT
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
# PART 5 — CREATE AND TRAIN NAIVE BAYES MODEL
# ============================================================

# GaussianNB continuous/numerical feature-lər üçün istifadə olunur.
model = GaussianNB()

# Model feature-lər və onların düzgün class label-ləri arasındakı
# ehtimal paylanmalarını öyrənir.
model.fit(X_train, y_train)

print("\nMODEL TRAINED!")
print("Class order:", class_names)
print("Class prior probabilities:", model.class_prior_)


# ============================================================
# PART 6 — MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

print("\nREAL vs PREDICTED CLASSES")
for real_label, predicted_label in zip(y_test[:10], y_pred[:10]):
    print(
        "Real:", class_names[real_label],
        "| Predicted:", class_names[predicted_label]
    )

"""
predict():
Yeni nümunənin hansı sinfə aid olduğunu qaytarır.

Məsələn:
0 -> Setosa
1 -> Versicolor
"""


# ============================================================
# PART 7 — PREDICT PROBABILITIES
# ============================================================

probabilities = model.predict_proba(X_test)

print("\nCLASS PROBABILITIES — FIRST FIVE TEST SAMPLES")
for i in range(min(5, len(X_test))):
    print("Actual:", class_names[y_test[i]])
    print("Setosa probability:", round(probabilities[i][0], 3))
    print("Versicolor probability:", round(probabilities[i][1], 3))
    print("Predicted:", class_names[y_pred[i]])
    print("-----------------------------")

"""
predict_proba():
Hər sinif üçün ehtimal qaytarır.

Məsələn:
Setosa      = 0.92
Versicolor  = 0.08

Bu halda model Setosa sinfini seçir, çünki 0.92 daha böyükdür.

İki sinifli bu nümunədə ehtimalların cəmi 1-ə bərabər olur
(yəni 100%).
"""


# ============================================================
# PART 8 — EVALUATE THE MODEL
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy, 3))
print("Accuracy (%):", round(accuracy * 100, 2), "%")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, target_names=class_names))

"""
Accuracy:
Modelin test nümunələrinin neçə faizini düzgün təsnif etdiyini göstərir.

Confusion Matrix:
Düzgün və səhv proqnozların sayını göstərir.
Bu nümunədə sətirlər real, sütunlar proqnozlaşdırılan siniflərdir.

Classification Report:
Precision, Recall və F1-score göstəricilərini təqdim edir.
Bu göstəricilərin detallı izahı ayrıca dərsdə keçirilə bilər.
"""


# ============================================================
# PART 9 — PREDICT A NEW FLOWER
# ============================================================

# Feature sırası vacibdir:
# [petal length (cm), petal width (cm)]
new_flower = [[1.5, 0.2]]

prediction = model.predict(new_flower)
probability = model.predict_proba(new_flower)

print("\nNEW FLOWER")
print("Features:", new_flower)
print("Predicted class:", class_names[prediction[0]])
print("Setosa probability:", round(probability[0][0], 3))
print("Versicolor probability:", round(probability[0][1], 3))


# ============================================================
# PART 10 — VISUALIZE THE DATA
# ============================================================

for class_id, class_name in enumerate(class_names):
    plt.scatter(
        X[y == class_id, 0],
        X[y == class_id, 1],
        label=class_name
    )

plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Naive Bayes — Iris Setosa vs Versicolor")
plt.legend()
plt.show()


# ============================================================
# PART 11 — NAIVE BAYES vs LOGISTIC REGRESSION
# ============================================================

"""
Hər ikisi Classification alqoritmidir.

Naive Bayes:
- Ehtimallara və Bayes teoreminə əsaslanır.
- Feature-lərin şərti müstəqil olduğunu fərz edir.
- Kiçik dataset-lərdə də sürətli işləyə bilər.

Logistic Regression:
- Sinif ehtimallarını modelin öyrəndiyi xətti əlaqə əsasında hesablayır.
- Feature-lərin müstəqil olması fərziyyəsinə ehtiyac duymur.

Vacib:
Hansı modelin daha yaxşı olması dataset-dən və problemdən asılıdır.
Bir model hər vəziyyətdə digərindən üstün deyil.
"""


# ============================================================
# PART 12 — MINI CHALLENGES
# ============================================================

"""
TASK 1:
new_flower dəyərini [[4.5, 1.5]] et.
Model hansı sinfi proqnozlaşdırır?

TASK 2:
predict() və predict_proba() arasındakı fərqi öz sözlərinlə izah et.

TASK 3:
test_size dəyərini 0.3 et.
Train və test nümunələrinin sayı necə dəyişdi?

TASK 4:
random_state dəyərini dəyiş.
Accuracy dəyişirmi? Niyə?

TASK 5:
Bu kodda GaussianNB() əvəzinə MultinomialNB() yazmaq olarmı?
Niyə? (İpucu: GaussianNB rəqəmsal davamlı feature-lər üçündür;
MultinomialNB daha çox söz sayları kimi count data üçün istifadə olunur.)

TASK 6:
Əvvəlki Logistic Regression dərsindəki nəticə ilə Naive Bayes
accuracy göstəricisini müqayisə et.
Eyni nəticə alındımı? Hansı model bu test bölünməsində daha yaxşı oldu?
"""


# ============================================================
# PART 13 — HOMEWORK
# ============================================================

"""
HOMEWORK — HW8

TASK 1 — ANLAYIŞLAR
Aşağıdakı terminləri 1-2 cümlə ilə izah et:
1. Naive Bayes
2. Bayes theorem
3. Prior probability
4. Likelihood
5. Posterior probability
6. predict()
7. predict_proba()

TASK 2 — CLASSIFICATION, YOXSA REGRESSION?
Aşağıdakı problemlərin hansı növ olduğunu yaz və səbəbini izah et:
1. E-mail-in spam olub-olmadığını müəyyən etmək.
2. Evin qiymətini təxmin etmək.
3. Müştərinin məhsulu alıb-almayacağını müəyyən etmək.
4. Sabah temperaturu proqnozlaşdırmaq.
5. Mesajın pozitiv, neqativ və ya neytral olduğunu tapmaq.

TASK 3 — KODLA TƏCRÜBƏ
1. new_flower dəyərini ən azı 3 fərqli qiymətlə yoxla.
2. Hər dəfə predict() və predict_proba() nəticələrini qeyd et.
3. Hansı feature dəyişəndə proqnoz dəyişdi, müşahidə et.

TASK 4 — DÜŞÜNDÜRÜCÜ SUAL
Naive Bayes niyə "Naive" adlanır?
Feature-lərin bir-birindən müstəqil olması fərziyyəsi real həyatda
həmişə doğrudurmu?

TASK 5 — ÖZ NÜMUNƏN
Spam e-mail təsnifatı üçün:
- Feature olaraq hansı məlumatlardan istifadə etmək olar?
- Target nə olacaq?
- Niyə bu Classification problemidir?
"""


# ============================================================
# PART 14 — LESSON SUMMARY
# ============================================================

print("""
LESSON SUMMARY

Naive Bayes       -> probability-based classification algorithm
GaussianNB()      -> Gaussian Naive Bayes modelini yaradır
fit(X, y)         -> modeli öyrədir
predict()         -> sinfi proqnozlaşdırır
predict_proba()   -> sinif ehtimallarını qaytarır
accuracy_score()  -> düzgün proqnozların faizini hesablayır
confusion_matrix()-> düzgün/səhv proqnozları göstərir

YADDA SAXLA:
Naive Bayes = EHTİMALLAR ƏSASINDA SİNİF SEÇİMİ

Əvvəlki dərslərlə əlaqə:
KNN                  -> yaxın qonşulara baxır
Logistic Regression  -> sinif ehtimalını model vasitəsilə hesablayır
Naive Bayes          -> Bayes teoremi və ehtimallardan istifadə edir
""")

"""
AI ENGINEERING — ML MODULU
PRAKTİK LAYİHƏ — SEULDA VELOSİPED KİRAYƏSİNİ PLANLA

Sən Seulun velosiped kirayə komandasında işləyirsən. Komanda əvvəlcədən
bilmək istəyir ki, müəyyən saatlarda nə qədər kirayəyə hazırlaşsın.
Bu dərsdə eyni CSV ilə iki suala cavab verəcəyik:

• Regression: Bir saatda neçə velosiped kirayə götürüləcək? → rented_bikes
• Classification: Saatda ən azı 1000 kirayə olacaqmı? → high_demand

high_demand artıq CSV-də hazırdır: 1 = ən azı 1000 kirayə, 0 = 1000-dən az.
1000 həddi bu sinif ssenarisində əlavə hazırlıq üçün seçilib. Hər sətir
bir saatdır və kirayə sayı bütün sistem üzrədir.

ORİJİNAL DATASET
Easwaramoorthy, S. (2020). Seoul Bike Sharing Demand.
UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
https://doi.org/10.24432/C5F62R
Lisenziya: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
Orijinal ZIP: https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip

Bu layihə üçün seoul_bike_ders.csv faylını yüklə və .py ilə eyni qovluğa
qoy. Dərs CSV-si UCI-nin bütün 8760 saatını saxlayır. Başlıqlar və tarix
formatı standartlaşdırılıb, bayram/işləmə statusu 0/1 kimi verilib,
is_weekend və high_demand əlavə olunub. UCI-dəki orijinal ZIP fərqli
sütun adları ilə gəlir. Bu skript paylaşılan dərs CSV-sini gözləyir.

Terminalda quraşdırma:
    python -m pip install pandas scikit-learn
Terminalda işə salmaq:
    python seoul_bike_tapsiriq.py

Hər hissənin TODO-larını yaz, sonra run et və nəticəni müəllimlə yoxla.
VS Code-da Python və Jupyter extension-ları varsa, # %% hissələrini
növbə ilə Run Cell et. Terminaldan da hər tamamlanan hissədən sonra
skripti əvvəldən run edə bilərsən. Boş hissələrdə pass saxla.
"""


# %%
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

# CSV-nin hazır dərs versiyasını oxumaq üçün bu yoldan istifadə et.
script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
csv_path = script_dir / "seoul_bike_ders.csv"
# Eyni sütunlara malik CSV-ni birbaşa URL-dən oxuyursansa, burada URL yaz.
CSV_SOURCE = csv_path

FEATURE_COLUMNS = [
    "hour", "is_weekend", "is_holiday", "service_open",
    "temperature_c", "humidity_pct", "wind_m_s", "visibility_10m",
    "dew_point_c", "solar_mj_m2", "rain_mm", "snow_cm",
]
CLUSTER_COLUMNS = ["hour", "temperature_c", "humidity_pct", "solar_mj_m2"]
TEST_SIZE = 0.20
RANDOM_STATE = 42
EXAMPLE_TIMESTAMP = "2018-09-20 18:00"


# %%
# ============================================================
# 01. CSV-Nİ OXU VƏ DATASET-İ YOXLA
# ============================================================
# TODO 1. pd.read_csv() ilə CSV_SOURCE-u oxu və DataFrame-i data adlandır.
# TODO 2. İlk 5 sətri, sətir/sütun sayını və sütun adlarını print et.
# TODO 3. data.info() ilə tiplərə bax. Boş xanaların ümumi sayını və
# duplicate sətirlərin sayını çıxart.
# TODO 4. timestamp-in artan sırada getdiyini və təkrar saat olmadığını
# yoxla. İlk və son saatı, həmçinin high_demand üçün sinif saylarını yazdır.
# Yoxlama nöqtəsi: 8760 sətir, 16 sütun, 0 boş xana, 0 duplicate sətir.
# Bu hissədə baxış və yoxlama kifayətdir.

print("\n01. CSV-Nİ OXU VƏ DATASET-İ YOXLA")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 02. ÜMUMİ HAZIRLIQ — X, y, TRAIN/TEST VƏ SCALING
# ============================================================
# TODO 1. FEATURE_COLUMNS ilə X-i seç. rented_bikes sütununu y_reg-ə,
# high_demand sütununu y_cls-ə yaz. timestamp və season izah üçündür.
# Hər iki hədəf X-dən kənarda qalır. Saatın kirayə sayını əvvəlcədən
# bilsəydik, sıx tələbatı proqnozlaşdırmağa ehtiyac qalmazdı.
# TODO 2. train_test_split(X, y_reg, y_cls, ...) çağırışında test_size
# olaraq TEST_SIZE və shuffle=False ver. Nəticə sırası:
# X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test.
# TODO 3. Train/test sətir saylarını, hər hissənin tarix aralığını və
# sinif saylarını print et. İlk 80% keçmiş, son 20% sonrakı saatlardır.
# TODO 4. StandardScaler ilə X_train-də fit_transform(), X_test-də
# transform() çağır. Nəticələri X_train_scaled və X_test_scaled kimi
# saxla. 9-cu hissədə sütun adı ilə seçmək üçün hər ikisini pd.DataFrame
# et və müvafiq X hissəsinin sütun adlarını və indeksini ver.
# Yoxlama nöqtəsi: train 7008, test 1752 saat. Test 19 sentyabr 2018-də başlayır.
# Eyni train/test bölgüsünü bütün hissələrdə saxla.

print("\n02. ÜMUMİ HAZIRLIQ — X, y, TRAIN/TEST VƏ SCALING")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 03. BASELINE — MODELLƏRİ NƏ İLƏ MÜQAYİSƏ EDİRİK?
# ============================================================
# TODO 1. DummyRegressor(strategy="median") qur. Train-də fit, test-də
# predict et. Bu model train kirayə sayının medianını hər saat üçün təkrarlayır.
# MAE və R²-ni çap et.
# TODO 2. DummyClassifier(strategy="most_frequent") qur. Train-də fit,
# test-də predict et. Bu model train-də ən çox görünən sinfi təkrarlayır.
# Accuracy (0–1), Recall (sinif 1) və confusion matrix-i çap et.
# Matris üçün labels=[0, 1] istifadə et. Sətirlər real, sütunlar proqnozdur.
# [[TN, FP], [FN, TP]]. FN sıx saatın model tərəfindən qaçırılmasıdır.
# TODO 3. reg_results və cls_results adlı siyahıları başlat. Hər baseline
# üçün nəticə tuple-ı əlavə et: (model adı, MAE, R²) və
# (model adı, accuracy, recall, FN, FP). Sonrakı hissələrdə həmin sıranı saxla.
# Yoxlama nöqtəsi: baseline neçə sıx saatı qaçırdı?

print("\n03. BASELINE — MODELLƏRİ NƏ İLƏ MÜQAYİSƏ EDİRİK?")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 04. KNN CLASSIFIER — YAXIN SAATLARA BAX
# ============================================================
# TODO 1. KNeighborsClassifier(n_neighbors=5) qur. Scaled train X və
# y_cls_train ilə fit et. Scaled test X üçün sinifləri proqnozlaşdır.
# TODO 2. İlk 5 real və proqnoz sinfini yan-yana print et.
# TODO 3. Accuracy, sıx saat recall-u və confusion matrix-i print et.
# (model adı, accuracy, recall, FN, FP) tuple-ını cls_results-a əlavə et.
# Yoxlama nöqtəsi: 5 qonşu bu layihədə nəyi bildirir?

print("\n04. KNN CLASSIFIER — YAXIN SAATLARA BAX")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 05. LINEAR REGRESSION — KİRAYƏ SAYINI TƏXMİN ET
# ============================================================
# TODO 1. LinearRegression() qur. Orijinal X_train ilə y_reg_train
# üzərində fit et. X_test üçün kirayə saylarını proqnozlaşdır.
# TODO 2. İlk 5 real və proqnoz sayını yan-yana çap et. Ekran üçün
# yuvarlaqlaşdıra bilərsən. Metrikləri orijinal proqnozlarla hesabla.
# TODO 3. MAE və R²-ni çap et, nəticəni reg_results-a əlavə et.
# Yoxlama nöqtəsi: MAE-nin vahidi nədir? Median baseline-dan yaxşıdırmı?

print("\n05. LINEAR REGRESSION — KİRAYƏ SAYINI TƏXMİN ET")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 06. POLYNOMIAL REGRESSION — DƏRƏCƏ 2
# ============================================================
# TODO 1. PolynomialFeatures(degree=2, include_bias=False) qur.
# X_train_scaled-də fit_transform(), X_test_scaled-də transform() et.
# Əvvəl və sonra feature sayını çap et.
# TODO 2. Yeni LinearRegression() qur və genişləndirilmiş train X ilə
# y_reg_train üzərində fit et. Genişləndirilmiş test X üçün predict et.
# TODO 3. İlk 5 real/proqnoz sayını, test MAE və R²-ni çap et.
# Nəticəni reg_results-a əlavə et. Linear Regression ilə müqayisə et.
# TODO 4. Testdə ən böyük mütləq xətanı tap. Həmin saatı, real kirayə
# sayını və proqnozu göstər. MAE və R² fərqli modelə üstünlük verirmi?
# Yoxlama nöqtəsi: degree=2 saat və temperaturdan hansı yeni sütunları
# yarada bilər? Daha çox sütun həmişə daha az test xətası verirmi?

print("\n06. POLYNOMIAL REGRESSION — DƏRƏCƏ 2")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 07. LOGISTIC REGRESSION — SIX SAAT SİQNALI
# ============================================================
# TODO 1. LogisticRegression(max_iter=1000) qur. Scaled train X və
# y_cls_train ilə fit et. Scaled test X üçün predict və predict_proba et.
# TODO 2. İlk 5 real/proqnoz sinfini və P(high_demand=1)-i çap et.
# Ehtimal sütununun idx-i model.classes_ sırasına uyğun gəlir.
# TODO 3. Accuracy, sıx saat recall-u və confusion matrix-i çap et.
# Nəticəni cls_results-a əlavə et.
# Yoxlama nöqtəsi: Logistic Regression bu hissədə hansı hədəfi öyrənir?

print("\n07. LOGISTIC REGRESSION — SIX SAAT SİQNALI")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 08. GAUSSIAN NAIVE BAYES — EYNİ SİQNALI BAŞQA ÜSULLA VER
# ============================================================
# TODO 1. GaussianNB() qur. Orijinal X_train və y_cls_train ilə fit et.
# X_test üzrə siqnal siniflərini proqnozlaşdır.
# TODO 2. İlk 5 real və proqnoz sinfini print et.
# TODO 3. Accuracy, sıx saat recall-u və confusion matrix-i çap et.
# Nəticəni cls_results-a əlavə et.
# Yoxlama nöqtəsi: Rütubət və temperatur bir-biri ilə əlaqəli ola bilərmi?
# Bu, Naive Bayes-in şərti müstəqillik fərziyyəsinə necə təsir edə bilər?

print("\n08. GAUSSIAN NAIVE BAYES — EYNİ SİQNALI BAŞQA ÜSULLA VER")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 09. K-MEANS — LABEL OLMADAN SAATLARI QRUPLA
# ============================================================
# TODO 1. Scaled train və test X-dən CLUSTER_COLUMNS sütunlarını seç.
# KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10) qur və
# yalnız seçdiyin train X ilə fit et. Burada y vermirik.
# TODO 2. Train üçün labels_, test üçün predict() ilə cluster ID-lərini
# al. Hər hissə üçün cluster saylarını və ilk 5 test cluster-ini çap et.
# TODO 3. Orijinal miqyasda train X-dən həmin sütunları götür, cluster
# sütunu əlavə et və groupby("cluster").mean() ilə profilləri çap et.
# Yoxlama nöqtəsi: Hansı qrup daha isti və günəşli görünür? Cluster 1
# ilə high_demand=1 arasında hansı fərq var?

print("\n09. K-MEANS — LABEL OLMADAN SAATLARI QRUPLA")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 10. SVM CLASSIFIER — LINEAR, POLYNOMIAL VƏ RBF KERNEL
# ============================================================
# TODO 1. Üç SVC qur: kernel="linear", kernel="poly", degree=3, coef0=1.0
# və kernel="rbf". Hər üçündə C=1.0, gamma="scale" ver.
# TODO 2. Hər modeli ayrıca və ya for dövründə scaled train X və
# y_cls_train ilə fit et. Scaled test X üçün predict et.
# TODO 3. Hər kernel üçün ilk 5 proqnozu, accuracy, sıx saat recall-u və
# confusion matrix-i çap et. Hər birini cls_results-a ayrıca əlavə et.
# Yoxlama nöqtəsi: Eyni məlumat və eyni C ilə kernel seçimi nəticəni
# necə dəyişdi? Hansı kernel daha az sıx saatı qaçırdı?

print("\n10. SVM CLASSIFIER — LINEAR, POLYNOMIAL VƏ RBF KERNEL")
pass  # Bu sətrin yerinə öz kodunu yaz.


# %%
# ============================================================
# 11. YEKUN — NƏTİCƏLƏRİ MÜQAYİSƏ ET VƏ QƏRARINI İZAH ET
# ============================================================
# TODO 1. reg_results-u DataFrame-ə çevir, MAE-yə görə artan sırada çap
# et. cls_results-u DataFrame-ə çevir, recall-a görə azalan sırada çap
# et. Hər cədvəldə baseline qalsın. Test nəticələrini öz qrupu daxilində oxu.
# TODO 2. EXAMPLE_TIMESTAMP üçün X_test-dən bir sətir seç. Həmin saat
# üçün Linear Regression-dan kirayə sayı, Logistic Regression-dan siqnal
# və ehtimal al. Logistic Regression-a həmin sətrin scaled X-ini ver.
# Sonra real rented_bikes və high_demand qiymətlərini də çap et.
# TODO 3. Öz sözlərinlə 3–5 cümləlik cavab yaz:
# • Kirayə sayını planlamaq üçün hansı model baseline-a nisbətən faydalıdır?
# • Sıx saatın qaçırılması önəmlidirsə hansı classifier-i növbəti
#   yoxlamaya aparardın? FN, recall və FP-dən istifadə et.
# • fit() modelə nə öyrətdi? Test saatları niyə daha sonrakı tarixlərdən seçildi?
# • Proqnoz verilən anda gələcək saatın hansı məlumatı məlum ola bilər?

print("\n11. YEKUN — NƏTİCƏLƏRİ MÜQAYİSƏ ET VƏ QƏRARINI İZAH ET")
pass  # Bu sətrin yerinə öz kodunu yaz.

# CAVABINI BURADA YAZ
# 1.
# 2.
# 3.

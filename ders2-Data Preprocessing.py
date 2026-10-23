# ============================================================
# DƏRS 2 — DATA PREPROCESSING
# MƏLUMATLARIN TƏMİZLƏNMƏSİ VƏ HAZIRLANMASI
# ============================================================
#
# Dərsin məqsədi:
# Dərsin sonunda şagird:
# 1. Data preprocessing-in nə olduğunu izah edə biləcək.
# 2. Natamam, təkrarlanan və səhv formatlı məlumatları tanıyacaq.
# 3. Missing values, duplicates, data types, outliers anlayışlarını
#    sadə dillə izah edəcək.
# 4. Pandas ilə məlumatları yoxlayıb sadə təmizləmə aparacaq.
# 5. KNN üçün feature-lərin ölçüsünün niyə vacib olduğunu anlayacaq.
# 6. Train/test split və data leakage haqqında ilkin anlayış əldə edəcək.
#
# Quraşdırma:
# python -m pip install pandas scikit-learn
#
# ============================================================
# 1. DATA PREPROCESSING NƏDİR?
# ============================================================
#
# Data preprocessing — modeli öyrətməzdən əvvəl məlumatları
# yoxlamaq, təmizləmək və model üçün uyğun formaya salmaq prosesidir.
#
# ML layihəsində model qurmaq ilk addım deyil. Əvvəlcə məlumatı
# tanımalı və onun keyfiyyətini yoxlamalıyıq.
#
# Sadə axın:
#
# Raw Data -> Inspect -> Clean -> Transform -> Train/Test Split
#          -> Model Training -> Evaluation
#
# Raw data — ilkin, hələ yoxlanılmamış məlumat.
# Clean data — mümkün səhvləri və uyğunsuzluqları yoxlanıb
#              uyğun şəkildə düzəldilmiş məlumat.
#
# Məsələn, bir şagirdin yaşı boş qalıbsa, çəkisi "unknown" yazılıbsa,
# eyni şagird iki dəfə qeyd olunubsa, dataset üzərində işləməliyik.
#
# Vacib fikir:
# "Garbage in, garbage out" — məlumat keyfiyyətsizdirsə,
# modelin nəticəsi də etibarsız ola bilər.
#
# ============================================================
# 2. PREPROCESSING NİYƏ VACİBDİR?
# ============================================================
#
# Təsəvvür et ki, modelə aşağıdakı məlumatları veririk:
#
# Name       Age      Height
# Aysel      14       160
# Murad      [boş]    172
# Nigar      13       unknown
# Aysel      14       160
#
# Burada problemlər:
# 1. Age sütununda çatışmayan dəyər var.
# 2. Height sütununda rəqəm əvəzinə "unknown" yazılıb.
# 3. Aysel haqqında eyni sətir iki dəfə qeyd olunub.
#
# Bu problemləri yoxlamadan modelə məlumat versək:
# - bəzi alqoritmlər boş dəyərlərlə işləyə bilməz;
# - səhv data type hesablama zamanı xəta yarada bilər;
# - təkrar sətirlər məlumatın paylanmasına təsir edə bilər;
# - fərqli formatlar modelə yanlış məlumat ötürə bilər.
#
# ============================================================
# 3. DATASET-İ İLK DƏFƏ YOXLAMAQ
# ============================================================
#
# Pandas dataset-i cədvəl kimi oxumağa və araşdırmağa kömək edir.
#
# Ən faydalı başlanğıc əmrlər:
#
# data.head()          -> ilk 5 sətri göstərir
# data.tail()          -> son 5 sətri göstərir
# data.shape           -> sətir və sütun sayı
# data.columns         -> sütun adları
# data.info()          -> sütunların tipləri və boş olmayan dəyərlər
# data.isnull().sum()  -> hər sütunda neçə boş dəyər olduğunu göstərir
# data.duplicated().sum() -> təkrarlanan sətirlərin sayı
# data.describe()      -> rəqəmsal sütunlar haqqında statistika
#
# ============================================================
# 4. PRAKTİK NÜMUNƏ ÜÇÜN DATASET YARADAQ
# ============================================================

import pandas as pd

data = pd.DataFrame({
    "name": ["Aysel", "Murad", "Nigar", "Aysel", "Rauf", "Lale "],
    "age": [14, None, 13, 14, 200, 15],
    "height_cm": [160, 172, None, 160, 168, 158],
    "city": ["Baku", "Ganja", "Baku", "Baku", "Ganja", "baku"],
    "study_hours": [2.0, 1.5, 3.0, 2.0, 4.0, 2.5]
})

print("İLK DATASET:")
print(data)

print("\nDataset ölçüsü:", data.shape)
print("\nSütun tipləri və boş olmayan dəyərlər:")
data.info()

print("\nHər sütunda boş dəyərlərin sayı:")
print(data.isnull().sum())

print("\nTəkrarlanan sətirlərin sayı:")
print(data.duplicated().sum())

# Müzakirə sualları:
# 1. Hansı sütunlarda boş dəyər var?
# 2. Hansı sətir təkrarlanıb?
# 3. age sütunundakı 200 dəyəri şübhəli görünürmü?
# 4. "Baku" və "baku" eyni şəhərdir, amma niyə fərqli görünür?


# ============================================================
# 5. MISSING VALUES — ÇATIŞMAYAN DƏYƏRLƏR
# ============================================================
#
# Missing value — məlumatın boş və ya mövcud olmadığı haldır.
# Pandas-da rəqəmsal boş dəyər çox vaxt NaN kimi göstərilir.
#
# Boş dəyərlərlə bağlı əsas yanaşmalar:
#
# 1. Sətiri silmək:
#    data.dropna()
#    Yalnız silmək məntiqlidirsə istifadə olunmalıdır.
#
# 2. Sütunun ortalaması ilə doldurmaq:
#    data["age"].fillna(data["age"].mean())
#
# 3. Median ilə doldurmaq:
#    data["age"].fillna(data["age"].median())
#
# 4. Kateqoriyalı sütunda ən çox rast gəlinən dəyərlə doldurmaq:
#    data["city"].fillna(data["city"].mode()[0])
#
# Hansı üsulun seçilməsi problemdən asılıdır.
# Boş dəyərləri hər dəfə kor-koranə silmək düzgün deyil.
#
# Median — sıralanmış dəyərlərin ortasında yerləşən dəyərdir.
# Kənar, çox böyük və ya çox kiçik qiymətlər olduqda median
# ortalamadan daha dayanıqlı ola bilər.
#
# Praktik olaraq boş dəyərləri dolduraq:

clean_data = data.copy()

clean_data["age"] = clean_data["age"].fillna(clean_data["age"].median())
clean_data["height_cm"] = clean_data["height_cm"].fillna(
    clean_data["height_cm"].median()
)

print("\nMISSING VALUES DOLDURULDUQDAN SONRA:")
print(clean_data)
print("\nBoş dəyərlərin sayı:")
print(clean_data.isnull().sum())

# Qeyd:
# Burada dərs nümunəsi üçün medianla doldururuq.
# Real ML layihəsində medianı train data-dan hesablamaq daha doğrudur.
# Bunu aşağıda data leakage hissəsində izah edəcəyik.


# ============================================================
# 6. DUPLICATES — TƏKRARLANAN SƏTİRLƏR
# ============================================================
#
# Duplicate — dataset-də eyni məlumatın bir neçə dəfə təkrarlanmasıdır.
#
# data.duplicated().sum() -> neçə təkrar sətir var?
# data.drop_duplicates()  -> təkrarlanan sətirləri silir.
#
# Təkrar sətirləri silməkdən əvvəl onların həqiqətən səhv təkrar
# olub-olmadığını yoxlamaq lazımdır. Bəzi layihələrdə eyni ölçülər
# təsadüfən bir neçə real nümunədə də ola bilər.
#
# Praktik nümunə:
clean_data = clean_data.drop_duplicates().copy()

print("\nDUPLICATES SİLİNDİKDƏN SONRA:")
print(clean_data)
print("Qalan sətirlərin sayı:", len(clean_data))


# ============================================================
# 7. DATA TYPES VƏ UYĞUNSUZ FORMATLAR
# ============================================================
#
# Data type — sütundakı məlumatın növüdür.
#
# int   -> tam ədəd, məsələn 14
# float -> kəsr ədəd, məsələn 158.5
# str   -> mətn, məsələn "Baku"
#
# Eyni məlumat fərqli formatlarda yazıla bilər:
# "Baku", "baku", " Baku "
#
# Bu mətnlər insana eyni görünə bilər, amma kompüter onları
# fərqli dəyərlər kimi qəbul edə bilər.
#
# Mətndə artıq boşluqları silək və şəhər adlarını eyniləşdirək:

clean_data["name"] = clean_data["name"].str.strip()
clean_data["city"] = clean_data["city"].str.strip().str.title()

print("\nFORMATLAR STANDARTLAŞDIRILDI:")
print(clean_data[["name", "city"]])

# Rəqəm kimi saxlanmalı sütunda mətn varsa, pd.to_numeric istifadə
# edilə bilər:
#
# data["age"] = pd.to_numeric(data["age"], errors="coerce")
#
# errors="coerce" çevrilə bilməyən dəyərləri NaN edir.
# Sonra həmin NaN dəyərlərini ayrıca yoxlamaq lazımdır.


# ============================================================
# 8. OUTLIERS — KƏNAR / ŞÜBHƏLİ DƏYƏRLƏR
# ============================================================
#
# Outlier — digər məlumatlardan çox uzaq olan dəyərdir.
# Məsələn, yaş sütununda 200 görünür.
#
# Bu dəyər səhv daxil edilmiş ola bilər, amma həmişə belə deyil.
# Əvvəlcə araşdırmaq lazımdır; avtomatik silmək düzgün yanaşma deyil.
#
# Sadə yoxlama:
print("\n200 yaş dəyəri olan sətir(lər):")
print(clean_data[clean_data["age"] > 100])

# Şagirdlər üçün sual:
# Bu dəyəri silmək, düzəltmək, yoxsa saxlayıb araşdırmaq lazımdır?
# Cavab kontekstdən asılıdır. Bu nümunədə 200 yaş real görünmədiyi
# üçün onu yoxlamaq lazımdır, amma əsl dəyəri bilmədən 14 yazmamalıyıq.


# ============================================================
# 9. CATEGORICAL DATA — MƏTN DƏYƏRLƏRİ
# ============================================================
#
# Bir çox ML alqoritmi mətn kateqoriyalarını birbaşa rəqəm kimi
# hesablaya bilmir. Buna görə bəzi kateqoriyaları rəqəmsal formaya
# çevirmək lazım gəlir. Bu proses encoding adlanır.
#
# Məsələn:
# city = Baku / Ganja
#
# One-hot encoding hər kateqoriya üçün ayrıca 0/1 sütunu yarada bilər.
#
# Bu dərsdə yalnız nəticəyə baxırıq:
encoding_example = pd.get_dummies(
    clean_data[["city"]],
    dtype=int
)

print("\nONE-HOT ENCODING NÜMUNƏSİ:")
print(encoding_example)

# Qeyd:
# Bütün mətn sütunlarını avtomatik rəqəmə çevirmək olmaz.
# "name" kimi unikal ad sütunu adətən model üçün faydalı feature deyil.
# Encoding üsulu məlumatın mənasından asılı olaraq seçilməlidir.


# ============================================================
# 10. FEATURE SCALING — ÖLÇÜLƏRİ YAXIN MIQYASA GƏTİRMƏK
# ============================================================
#
# Bu hissə KNN mövzusu ilə birbaşa bağlıdır.
#
# KNN ən yaxın qonşuları məsafəyə əsasən tapır.
# Tutaq ki, iki feature var:
#
# age = 15
# income = 50000
#
# Bu feature-lərin rəqəmsal ölçüləri çox fərqlidir.
# Böyük rəqəmlərlə ölçülən sütun məsafəyə həddindən artıq təsir edə bilər.
#
# Feature scaling — feature-ləri müqayisə edilə bilən miqyasa gətirməkdir.
#
# İki məşhur üsul:
# 1. StandardScaler — dəyərləri orta 0, standart kənarlaşma 1
#    ətrafında standartlaşdırır.
# 2. MinMaxScaler — dəyərləri adətən 0 ilə 1 arasına gətirir.
#
# Scaling hər model üçün mütləq deyil, amma KNN kimi məsafəyə
# əsaslanan modellər üçün çox vaxt əhəmiyyətlidir.
#
# NÜMUNƏ:

from sklearn.preprocessing import StandardScaler

scale_data = pd.DataFrame({
    "age": [12, 14, 16, 18, 20],
    "monthly_game_minutes": [100, 500, 1000, 2000, 3000]
})

scaler = StandardScaler()
scaled_values = scaler.fit_transform(scale_data)

scaled_data = pd.DataFrame(
    scaled_values,
    columns=scale_data.columns
)

print("\nSCALING-DƏN ƏVVƏL:")
print(scale_data)

print("\nSTANDARD SCALER-DƏN SONRA:")
print(scaled_data.round(2))

# Müqayisə et:
# age sütununda dəyərlər təxminən 12-20 aralığındadır.
# monthly_game_minutes isə 100-3000 aralığındadır.
# Scaling bu fərqi azaldaraq feature-lərin müqayisəsinə kömək edir.


# ============================================================
# 11. TRAIN / TEST SPLIT VƏ DATA LEAKAGE
# ============================================================
#
# Train data — modelin öyrənməsi üçün istifadə olunur.
# Test data — modelin əvvəldən görmədiyi məlumatlarda necə işlədiyini
# yoxlamaq üçün saxlanılır.
#
# Vacib qayda:
# Preprocessing zamanı bəzi parametrlər məlumatdan öyrənilir.
# Məsələn, StandardScaler orta və standart kənarlaşmanı hesablayır.
# Bu parametrləri bütün dataset-dən hesablasaq, test məlumatı
# haqqında məlumat train prosesinə sızmış ola bilər.
# Buna data leakage deyilir.
#
# Düzgün yanaşma:
# 1. Əvvəl train/test split.
# 2. Scaler-i yalnız X_train üzərində fit et.
# 3. X_train və X_test üçün həmin scaler-i transform et.
#
# Aşağıdakı nümunə Iris datasetindən istifadə edir.
# IRIS.csv faylı varsa, bu hissə işləyəcək.
# Fayl tapılmasa, şagirdlərə xəta vermədən hissəni ötürürük.

from pathlib import Path
from sklearn.model_selection import train_test_split

iris_path = Path(__file__).with_name("IRIS.csv")

if iris_path.exists():
    iris_data = pd.read_csv(iris_path)

    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]

    X_iris = iris_data[feature_columns]
    y_iris = iris_data["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_iris,
        y_iris,
        test_size=0.2,
        random_state=42,
        stratify=y_iris
    )

    iris_scaler = StandardScaler()

    # Fit yalnız train data-da edilir.
    X_train_scaled = iris_scaler.fit_transform(X_train)

    # Test data-da yeni fit etmirik; train-dən öyrənilmiş scaler-i tətbiq edirik.
    X_test_scaled = iris_scaler.transform(X_test)

    print("\nIRIS DATASET — SPLIT VƏ SCALING")
    print("Train nümunələrinin sayı:", len(X_train))
    print("Test nümunələrinin sayı:", len(X_test))
    print("Train data scaling-dən sonra ilk 3 sətir:")
    print(pd.DataFrame(X_train_scaled, columns=feature_columns).head(3))
    print("Test data scaling-dən sonra ilk 3 sətir:")
    print(pd.DataFrame(X_test_scaled, columns=feature_columns).head(3))
else:
    print(
        "\nIRIS.csv tapılmadığı üçün train/test və scaling "
        "nümunəsi ötürüldü."
    )
    print("İstəsən, IRIS.csv faylını bu .py faylı ilə eyni qovluğa qoy.")


# ============================================================
# 12. PREPROCESSING ÜÇÜN SADƏ CHECKLIST
# ============================================================
#
# Hər dataset-də eyni əməliyyatların hamısı lazım olmaya bilər.
# Dataset-i tanıdıqdan sonra uyğun addımları seçirik.
#
# [ ] Dataset və sütunlar yoxlanıldı.
# [ ] Missing values yoxlanıldı.
# [ ] Duplicate sətirlər araşdırıldı.
# [ ] Data type-lar yoxlanıldı.
# [ ] Format uyğunsuzluqları araşdırıldı.
# [ ] Outlier-lər araşdırıldı.
# [ ] Lazım olan categorical feature-lər encode edildi.
# [ ] Lazım olduqda feature scaling edildi.
# [ ] Train/test split düzgün aparıldı.
# [ ] Preprocessing parametrləri train data-da öyrədildi.
#
# Yadda saxla:
# Preprocessing bütün dataset-lərə eyni qaydada tətbiq olunan
# məcburi siyahı deyil. Probleminə və məlumatına uyğun qərar verməlisən.


# ============================================================
# 13. HƏLL EDİLMİŞ NÜMUNƏ — BOŞ DƏYƏRİ DOLDUR
# ============================================================

scores = pd.DataFrame({
    "student": ["Ali", "Leyla", "Samir", "Ayla"],
    "score": [80, None, 90, 70]
})

print("\nHƏLL EDİLMİŞ NÜMUNƏ — ƏVVƏL:")
print(scores)

median_score = scores["score"].median()
scores["score"] = scores["score"].fillna(median_score)

print("\nMEDIAN İLƏ DOLDURULDUQDAN SONRA:")
print(scores)

# Burada mövcud qiymətlər 70, 80 və 90-dır.
# Median = 80. Boş qiymət 80 ilə doldurulur.
# Bu sadə nümunədə məqsəd fillna() metodunu başa düşməkdir.


# ============================================================
# 14. MÜSTƏQİL PRAKTİK TAPŞIRIQLAR
# ============================================================
#
# TASK 1:
# Aşağıdakı siyahıdan DataFrame yarat:
# students = {
#     "name": ["Ali", "Leyla", "Ali", "Murad"],
#     "age": [13, None, 13, 15],
#     "score": [85, 90, 85, None]
# }
#
# Et:
# 1. Dataset-i çap et.
# 2. Boş dəyərlərin sayını tap.
# 3. Təkrarlanan sətirlərin sayını tap.
# 4. Təkrar sətirləri sil.
# 5. score sütunundakı boş dəyəri medianla doldur.
#
# TASK 2:
# Aşağıdakı dəyərləri standartlaşdır:
# ["Baku", "baku", " Baku ", "Ganja", "ganja "]
# Məqsəd: şəhər adlarının ilk hərfi böyük, qalan hərfləri kiçik olsun
# və əvvəl/son boşluqlar silinsin.
#
# TASK 3:
# age və monthly_game_minutes feature-ləri olan kiçik DataFrame yarat.
# StandardScaler tətbiq et və əvvəl/son nəticələri müqayisə et.
#
# TASK 4:
# Niyə scaler-i əvvəlcə bütün dataset-də fit edib, sonra train/test
# bölmək düzgün yanaşma deyil? 2-3 cümlə ilə izah et.


# ============================================================
# 15. EV TAPŞIRIĞI
# ============================================================
#
# Bir DataFrame yarat və ən azı 8 sətir, 4 sütun daxil et.
# Məsələn: kitablar, oyunlar, idman nəticələri və ya şagirdlərin
# dərs vərdişləri haqqında məlumat seçə bilərsən.
#
# Tələblər:
# 1. Ən azı bir boş dəyər olsun.
# 2. Ən azı bir təkrarlanan sətir olsun.
# 3. Bir mətn sütununda format uyğunsuzluğu olsun
#    (məsələn, "Baku", "baku", " Baku ").
# 4. Dataset-i yoxla: head(), info(), isnull().sum(), duplicated().sum()
# 5. Boş dəyərləri uyğun üsulla həll et və seçimini şərhdə izah et.
# 6. Təkrar sətirləri araşdır və lazım gələrsə sil.
# 7. Mətn formatını standartlaşdır.
# 8. Təmizləmədən əvvəl və sonra dataset-i çap et.
# 9. 3-5 cümlə ilə hansı problemləri həll etdiyini izah et.
#
# İstəyə görə əlavə:
# Rəqəmsal sütunlara StandardScaler tətbiq et və nəticəni müqayisə et.
#
# ============================================================
# 16. QISA YEKUN
# ============================================================
#
# - Data preprocessing modeldən əvvəl məlumatı yoxlamaq və hazırlamaqdır.
# - Missing values boş dəyərlərdir; onları silmək və ya doldurmaq olar.
# - Duplicates təkrarlanan sətirlərdir; əvvəlcə araşdırılmalıdır.
# - Data types və formatlar uyğun olmalıdır.
# - Outlier şübhəli dəyər ola bilər, amma səbəbsiz silinməməlidir.
# - Encoding bəzi kateqoriyaları rəqəmsal formaya çevirir.
# - Scaling feature-lərin ölçü miqyasını uyğunlaşdırır.
# - KNN məsafədən istifadə etdiyinə görə scaling ona təsir edə bilər.
# - Scaler yalnız train data-da fit edilməlidir.
#
# ƏN VACİB FİKİR:
# Modelə keçməzdən əvvəl datanı tanı, yoxla və uyğun şəkildə hazırla.
# ============================================================

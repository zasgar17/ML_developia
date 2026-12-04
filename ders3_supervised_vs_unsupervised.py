"""
DƏRS 3 — SUPERVISED və UNSUPERVISED LEARNING
AI / Machine Learning kursu

Məqsədlər:
- Supervised və Unsupervised Learning fərqini anlamaq.
- Labeled və unlabeled data anlayışlarını öyrənmək.
- Classification və Clustering anlayışlarını tanımaq.
- KNN və K-Means nümunələrini müqayisə etmək.

Lazım olan kitabxana:
    pip install scikit-learn
"""

# ============================================================
# 1. KEÇƏN DƏRSİN QISA TƏKRARI — DATA PREPROCESSING
# ============================================================

"""
Modeli öyrətməzdən əvvəl datanı hazırlayırıq:
- Missing values: boş dəyərləri yoxlamaq və işləmək.
- Duplicates: təkrarlanan sətirləri tapmaq.
- Data types: sütunların tiplərini yoxlamaq.
- Inconsistent values: formatları standartlaşdırmaq.
- Outliers: şübhəli və həddindən artıq fərqli dəyərləri araşdırmaq.
- Encoding: kateqoriyaları rəqəmlərə çevirmək.
- Scaling: ədədi feature-lərin miqyasını uyğunlaşdırmaq.
- Train/test split: datanı təlim və test hissələrinə ayırmaq.

Bu dərsdə modelin datadan necə öyrəndiyini araşdıracağıq.
"""


# ============================================================
# 2. MACHINE LEARNING-DƏ İKİ ƏSAS ÖYRƏNMƏ YANAŞMASI
# ============================================================

"""
1. Supervised Learning — müəllimli öyrənmə.
   Modelə nümunələrlə birlikdə onların düzgün cavabları da verilir.

2. Unsupervised Learning — müəllimsiz öyrənmə.
   Modelə düzgün cavablar verilmir. Model datadakı oxşarlıqları,
   fərqləri və qrupları özü tapmağa çalışır.

Analogiya:
Supervised: müəllim suallarla yanaşı düzgün cavabları da göstərir.
Unsupervised: cavablar verilmir; şagird nümunələri müşahidə edib
oxşarlıqlarına görə qruplaşdırır.
"""


# ============================================================
# 3. LABELED DATA və UNLABELED DATA
# ============================================================

"""
Labeled Data — feature-lərlə yanaşı düzgün cavab (label/target) var.

    weight   color    fruit
    150      red      apple
    170      green    apple
    20       red      cherry
    25       dark     cherry

    X = weight, color
    y = fruit

Unlabeled Data — feature-lər var, amma düzgün cavab sütunu yoxdur.

    weight   color
    150      red
    170      green
    20       red
    25       dark

Yadda saxla:
Labeled data = X + y
Unlabeled data = yalnız X
"""


# ============================================================
# 4. SUPERVISED LEARNING
# ============================================================

"""
Supervised Learning zamanı modelə:
- Input data (X)
- Düzgün cavablar (y)

verilir. Model X və y arasındakı əlaqəni öyrənir.
Sonra yeni X təqdim edildikdə y-ni proqnozlaşdırmağa çalışır.

Misallar:
- E-mail spamdır, yoxsa normal?
- Şəkildə pişik var, yoxsa it?
- Ev hansı qiymətə satıla bilər?
- Şagird imtahandan keçəcək, yoxsa yox?

Supervised Learning-in iki əsas tapşırıq növü:
1. Classification
2. Regression

Bu iki anlayışı növbəti dərsdə ayrıca öyrənəcəyik.
"""


# ============================================================
# 5. PRAKTİK NÜMUNƏ — KNN CLASSIFICATION
# ============================================================

"""
Əvvəlki dərsdə KNN alqoritmini öyrənmişdik.
KNN Supervised Learning alqoritmidir: çünki training data-da
hər nümunənin düzgün sinfi (label) mövcuddur.
"""

from sklearn.neighbors import KNeighborsClassifier

# # X — meyvələrin çəkisi
# X = [[150], [170], [20], [25], [160], [22]]

# # y — meyvələrin düzgün sinfi
# y = ["apple", "apple", "cherry", "cherry", "apple", "cherry"]

# model = KNeighborsClassifier(n_neighbors=3)

# # Modelə feature-lər və düzgün cavablar verilir
# model.fit(X, y)

# # Yeni meyvənin çəkisi 155 qramdır
# new_fruit = [[155]]
# prediction = model.predict(new_fruit)

# print("Predicted fruit:", prediction[0])

"""
İzah:
- X: modelin istifadə etdiyi məlumat (çəki).
- y: düzgün cavab (apple/cherry).
- fit(X, y): modelə nümunələri və cavabları təqdim edir.
- predict(...): yeni nümunənin sinfini təxmin edir.

Sual: Niyə bu Supervised Learning-dir?
Cavab: Çünki model öyrənərkən düzgün label-ları görür.
"""


# ============================================================
# 6. UNSUPERVISED LEARNING
# ============================================================

"""
Unsupervised Learning zamanı modelə yalnız feature-lər verilir.
Əvvəlcədən düzgün cavab (target y) təqdim edilmir.

Model datadakı:
- oxşarlıqları,
- fərqləri,
- qrupları,
- gizli strukturları

tapmağa çalışır.

Misallar:
- Müştəriləri alış-veriş davranışlarına görə qruplaşdırmaq.
- Oxşar xəbərləri bir yerə toplamaq.
- Oxşar xüsusiyyətli şəkilləri qruplaşdırmaq.
"""


# ============================================================
# 7. CLUSTERING NƏDİR?
# ============================================================

"""
Clustering — oxşar nümunələri eyni qrupa (cluster) yerləşdirməkdir.

Modelə əvvəlcədən "bu müştəri A qrupundadır" demirik.
Model feature-lərə əsasən qrupları özü formalaşdırır.

Məsələn:
- Age — müştərinin yaşı.
- Spending Score — alış-veriş göstəricisi.

Model oxşar yaş və davranış göstəricisi olan müştəriləri
eyni cluster-da birləşdirə bilər.

Cluster 0 və Cluster 1 sadəcə qrup identifikatorlarıdır.
Onların öz-özlüyündə "yaxşı" və ya "pis" mənası yoxdur.
"""


# ============================================================
# 8. PRAKTİK NÜMUNƏ — K-MEANS
# ============================================================

"""
K-Means məşhur clustering alqoritmidir.
K — yaratmaq istədiyimiz cluster sayıdır.

Aşağıdakı dataset-də yalnız müştərilərin yaşı və spending score-u var.
Düzgün qrup label-ı verilmir.
"""

from sklearn.cluster import KMeans

# Hər sətir bir müştəridir: [age, spending_score]
customer_data = [
    [18, 80],
    [20, 75],
    [22, 85],
    [45, 20],
    [48, 25],
    [50, 15],
    [19, 90],
    [47, 18]
]

# Model 2 cluster yaratmağa çalışacaq
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)

# Yalnız feature-lər verilir; y yoxdur
kmeans.fit(customer_data)

# Hər müştərinin aid olduğu cluster nömrəsi
cluster_labels = kmeans.labels_

for index, cluster in enumerate(cluster_labels):
    print(f"Customer {index + 1} -> Cluster {cluster}")

"""
İzah:
- customer_data: yalnız feature-lərdən ibarətdir.
- n_clusters=2: model 2 qrup yaratmağa çalışır.
- fit(customer_data): model datadakı oxşarlıqları araşdırır.
- labels_: hər nümunənin hansı cluster-a aid olduğunu göstərir.

Vacib:
K-Means-in labels_ nəticəsi əvvəlcədən verilmiş düzgün cavab deyil.
Bu, modelin özü tərəfindən yaradılmış cluster nömrələridir.
"""


# ============================================================
# 9. SUPERVISED və UNSUPERVISED — MÜQAYİSƏ
# ============================================================

"""
Supervised Learning:
- Labeled data istifadə edir.
- Düzgün cavab (y) mövcuddur.
- Məqsəd yeni nümunə üçün proqnoz verməkdir.
- Nümunə alqoritm: KNN.

Unsupervised Learning:
- Unlabeled data istifadə edir.
- Əvvəlcədən düzgün cavab (y) yoxdur.
- Məqsəd datadakı strukturu və oxşarlıqları tapmaqdır.
- Nümunə alqoritm: K-Means.

Yadda saxlamaq üçün:
Supervised = düzgün cavabları göstəririk.
Unsupervised = düzgün cavabları göstərmirik, qrupları axtarırıq.
"""


# ============================================================
# 10. SİTUASİYALARI MÜƏYYƏN ET
# ============================================================

"""
Aşağıdakı problemlərin hansı öyrənmə növünə aid olduğunu tap:

1. E-mail-lər əvvəlcədən spam və normal kimi işarələnib.
   Model yeni e-mail-in spam olub-olmadığını müəyyən edir.

2. Müştərilərin alış-veriş məlumatları var, amma qrupları məlum deyil.
   Model oxşar müştəriləri qruplaşdırır.

3. Evlərin sahəsi və satış qiyməti verilib.
   Model yeni evin qiymətini təxmin edir.

4. İstifadəçilər musiqi dinləmə davranışlarına görə qruplaşdırılır.

Cavablar:
1. Supervised Learning
2. Unsupervised Learning
3. Supervised Learning
4. Unsupervised Learning
"""


# ============================================================
# 11. SINIF TAPŞIRIQLARI
# ============================================================

"""
TAPŞIRIQ 1 — LABELED, YOXSA UNLABELED?

A)
    hours_studied    exam_result
    2                fail
    5                pass
    7                pass

B)
    hours_studied
    2
    5
    7

Suallar:
1. Hansı dataset labeled data-dır?
2. Hansı dataset unlabeled data-dır?
3. A dataset-ində feature hansıdır?
4. A dataset-ində label hansıdır?

TAPŞIRIQ 2 — ÖYRƏNMƏ NÖVÜNÜ SEÇ

Hər birinin qarşısında Supervised və ya Unsupervised yaz:
1. Etiketli şəkillərdən pişik və iti tanımaq.
2. Müştəriləri davranışlarına görə 3 qrupa ayırmaq.
3. Keçmiş ev qiymətlərinə əsasən yeni evin qiymətini təxmin etmək.
4. Oxşar məqalələri avtomatik qruplaşdırmaq.

TAPŞIRIQ 3 — K-MEANS PARAMETRİ

KMeans(n_clusters=3) nə deməkdir?

A) Model 3 feature istifadə edəcək.
B) Model 3 cluster yaratmağa çalışacaq.
C) Dataset-də 3 sətir olacaq.
D) Model 3 dəfə predict edəcək.

Düzgün cavab: B
"""


# ============================================================
# 12. EV TAPŞIRIĞI — HW3
# ============================================================

"""
TASK 1 — SİTUASİYALARI TƏSNİF ET

Hər situasiyanın Supervised, yoxsa Unsupervised olduğunu yaz
və səbəbini bir cümlə ilə izah et.

1. Bank əvvəlki əməliyyatları fraud / not fraud kimi işarələyib.
   Model yeni əməliyyatın şübhəli olub-olmadığını müəyyən edir.

2. Şirkət müştəriləri yaş və alış-veriş göstəricilərinə görə
   qruplaşdırmaq istəyir. Əvvəlcədən qrup adları yoxdur.

3. Şagirdlərin əvvəlki imtahan nəticələri və dərs oxuma saatları
   verilib. Model yeni şagirdin nəticəsini təxmin edir.

4. Film platforması istifadəçiləri baxış vərdişlərinə görə qruplaşdırır.

TASK 2 — LABELED və UNLABELED DATA

Özün eyni mövzu üzrə iki dataset qur:
- 5 sətirlik labeled dataset (ən azı 2 feature və 1 label).
- 5 sətirlik unlabeled dataset.

Cavablandır:
1. Hansı sütunlar feature-dir?
2. Label hansı dataset-də var?
3. Hansı dataset Supervised Learning üçün uyğundur?

TASK 3 — K-MEANS TƏCRÜBƏSİ

Yuxarıdakı customer_data nümunəsini dəyiş:
- Özün ən azı 8 müştəri məlumatı yaz.
- KMeans-də n_clusters=2 istifadə et.
- Sonra n_clusters=3 et.
- Nəticələri müqayisə et.

Suallar:
1. Cluster sayı dəyişdikdə qruplaşma necə dəyişdi?
2. Modelə əvvəlcədən müştərilərin düzgün qrupları verilmişdimi?

TASK 4 — QISA CAVAB

Öz sözlərinlə izah et:
1. Supervised Learning nədir?
2. Unsupervised Learning nədir?
3. Labeled data nədir?
4. Clustering nədir?
5. KNN və K-Means arasında əsas fərq nədir?
"""


# ============================================================
# 13. DƏRSİN YEKUNU
# ============================================================

"""
ƏSAS FİKİRLƏR:

1. Supervised Learning labeled data ilə işləyir.
2. Unsupervised Learning-də əvvəlcədən verilmiş target label yoxdur.
3. Classification — əvvəlcədən müəyyən edilmiş siniflərdən birini seçməkdir.
4. Regression — ədədi qiymət proqnozlaşdırmaqdır.
5. Clustering — oxşar nümunələri qruplaşdırmaqdır.
6. KNN — Supervised Learning alqoritmidir.
7. K-Means — Unsupervised Learning alqoritmidir.

NÖVBƏTİ DƏRS:
CLASSIFICATION vs REGRESSION
Model nə vaxt sinif seçir, nə vaxt ədədi qiymət təxmin edir?
"""

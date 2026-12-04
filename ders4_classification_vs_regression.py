"""
DƏRS 4 — CLASSIFICATION vs REGRESSION
AI / MACHINE LEARNING KURSU

Məqsədlər:
1. Classification və Regression fərqini anlamaq.
2. Categorical və numerical target fərqini öyrənmək.
3. KNN Classification və Linear Regression nümunələrini işlətmək.
4. Verilən problemə uyğun ML tapşırığını seçmək.

Lazım olan kitabxana:
    pip install scikit-learn
"""

# ============================================================
# 1. KEÇƏN DƏRSLƏRLƏ ƏLAQƏ
# ============================================================

"""
Supervised Learning zamanı modelə feature-lərlə yanaşı düzgün
cavablar (labels/targets) da verilir.

Supervised Learning-in iki əsas tapşırıq növü:
1. Classification
2. Regression

Hər ikisi Supervised Learning-dir, çünki model əvvəlki nümunələrin
düzgün cavablarından öyrənir.
"""


# ============================================================
# 2. CLASSIFICATION NƏDİR?
# ============================================================

"""
Classification — modelin nümunəni müəyyən bir sinfə və ya kateqoriyaya
aid etməsidir.

Modelin cavabı kateqoriya olur.

Nümunələr:
- E-mail: spam / not spam
- Şəkil: cat / dog
- İmtahan nəticəsi: pass / fail
- Bank əməliyyatı: fraud / normal
- Meyvə: apple / cherry

Modeldən konkret rəqəm hesablamaq yox, düzgün sinfi seçmək tələb olunur.

Classification output:
"spam", "cat", "pass", "fraud" və s.
"""


# ============================================================
# 3. CLASSIFICATION — KNN NÜMUNƏSİ
# ============================================================

"""
Məsələ:
Meyvənin çəkisinə əsasən onun apple, yoxsa cherry olduğunu tapaq.

X (feature): weight — çəki
y (target): fruit — meyvənin növü

Bu Classification problemidir, çünki nəticə kateqoriyadır.
"""

# from sklearn.neighbors import KNeighborsClassifier

# X_fruit = [[150], [170], [20], [25], [160], [22]]
# y_fruit = ["apple", "apple", "cherry", "cherry", "apple", "cherry"]

# classifier = KNeighborsClassifier(n_neighbors=3)
# classifier.fit(X_fruit, y_fruit)

# new_fruit = [[155]]
# fruit_prediction = classifier.predict(new_fruit)

# print("Classification result:", fruit_prediction[0])

"""
İzah:
- X_fruit: modelin istifadə etdiyi feature — çəki.
- y_fruit: meyvələrin düzgün sinifləri.
- KNeighborsClassifier: Classification modelidir.
- fit(X, y): modelə nümunələri və düzgün cavabları öyrədir.
- predict(): yeni nümunənin sinfini təxmin edir.

Nəticə "apple" kimi kateqoriyadır.
"""


# ============================================================
# 4. REGRESSION NƏDİR?
# ============================================================

"""
Regression — modelin ədədi, ölçülə bilən qiyməti proqnozlaşdırmasıdır.

Modelin cavabı numerical value olur.

Nümunələr:
- Evin qiymətini təxmin etmək.
- Sabahkı temperaturu proqnozlaşdırmaq.
- Avtomobilin yanacaq sərfiyyatını təxmin etmək.
- Şagirdin imtahandan neçə bal toplayacağını təxmin etmək.
- Məhsulun aylıq satış sayını təxmin etmək.

Regression output:
125000 manat, 24.5 dərəcə, 82.3 bal və s.
"""


# ============================================================
# 5. REGRESSION — LINEAR REGRESSION NÜMUNƏSİ
# ============================================================

"""
Məsələ:
Şagirdin dərs oxuduğu saatlara əsasən imtahandan neçə bal
toplaya biləcəyini təxmin edək.

X (feature): study_hours
y (target): exam_score

Bu Regression problemidir, çünki nəticə ədədi qiymətdir.

Qeyd: Rəqəmlər yalnız öyrənmə məqsədli nümunə datasıdır.
"""

from sklearn.linear_model import LinearRegression

X_hours = [[1], [2], [3], [4], [5], [6]]
y_scores = [45, 50, 58, 65, 72, 80]

regressor = LinearRegression()
regressor.fit(X_hours, y_scores)

new_student = [[4.5]]
score_prediction = regressor.predict(new_student)

print("Regression result:", score_prediction[0])

"""
İzah:
- X_hours: dərs oxuma saatları.
- y_scores: həmin saatlara uyğun imtahan balları.
- LinearRegression(): Linear Regression modelini yaradır.
- fit(): X və y arasındakı əlaqəni öyrənir.
- predict(): yeni saat sayı üçün balı təxmin edir.

Nəticə məsələn 68.5 ola bilər.
Bu ədədi qiymətdir, ona görə Regression-dır.

Regression nəticəsinin tam ədəd olması vacib deyil.
Onluq ədəd də ola bilər.
"""


# ============================================================
# 6. ƏSAS FƏRQ — MODELİN CAVABI NƏ FORMADADIR?
# ============================================================

"""
Əgər cavab kateqoriyadırsa:
    Classification

Əgər cavab ölçülə bilən ədədi qiymətdirsə:
    Regression

Problem                              Növ
------------------------------------------------
E-mail spamdır, ya yox?              Classification
Evin qiyməti neçə manatdır?         Regression
Şəkildə pişik, yoxsa it var?        Classification
Sabah temperatur neçə olacaq?       Regression
Şagird keçəcək, yoxsa qalacaq?      Classification
Şagird neçə bal toplayacaq?         Regression

Yadda saxla:
Classification = HANSI SİNİF?
Regression = NƏ QƏDƏR / NEÇƏ?
"""


# ============================================================
# 7. CATEGORICAL və NUMERICAL TARGET
# ============================================================

"""
Classification target:
- Kateqorik (categorical) olur.
- Məsələn: "apple", "cherry", "spam", "not spam".
- Bəzən 0 və 1 kimi rəqəmlərlə kodlaşdırıla bilər.

Regression target:
- Ədədi (numerical) olur.
- Məsələn: 25.5, 120000, 87.0.

VACİB:
Target sütununda rəqəm görmək avtomatik Regression demək deyil!

Məsələn:
    0 = cat
    1 = dog

Burada 0 və 1 sadəcə siniflərin kodlarıdır.
Bu yenə Classification problemidir.

Əsas məsələ rəqəmin görünməsi deyil, onun nəyi ifadə etməsidir.
"""


# ============================================================
# 8. MODEL NÜMUNƏLƏRİ
# ============================================================

"""
Classification modelləri:
- KNeighborsClassifier
- DecisionTreeClassifier
- LogisticRegression

Regression modelləri:
- LinearRegression
- DecisionTreeRegressor
- KNeighborsRegressor

Qarışdırıcı məqam:
Logistic Regression adında "Regression" sözü olsa da,
əsasən Classification üçün istifadə olunur.

Modelin adını əzbərləməkdənsə, problemin məqsədini və output-un
formasını anlamaq daha vacibdir.
"""


# ============================================================
# 9. EYNİ FEATURE-LƏR, FƏRQLİ TARGET
# ============================================================

"""
Tutaq ki, məktəbin datasında bunlar var:
- attendance — davamiyyət
- study_hours — dərs oxuma saatı

Problem A:
Bu məlumatlarla şagirdin imtahandan keçib-keçməyəcəyini tapırıq.

Target: 
    pass / fail

Bu Classification-dır, çünki cavab sinifdir.

Problem B:
Bu məlumatlarla şagirdin neçə bal toplayacağını tapırıq.

Target:
    0-dan 100-ə qədər bal

Bu Regression-dır, çünki cavab ədədi qiymətdir.

Eyni feature-lərdən istifadə etmək mümkündür.
Problem növünü əsasən target-in mənası müəyyən edir.
"""


# ============================================================
# 10. SINIF TAPŞIRIĞI — CLASSIFICATION, YOXSA REGRESSION?
# ============================================================

"""
Hər problemi Classification və ya Regression kimi təsnif et.

1. Telefonun qiymətini təxmin etmək.
2. Şəklin pişik və ya it olduğunu müəyyən etmək.
3. Sabah yağış yağacaq, ya yağmayacaq?
4. Sabah havanın temperaturunu təxmin etmək.
5. Müştərinin məhsulu alıb-almayacağını təxmin etmək.
6. Bir ay ərzində satılacaq məhsul sayını təxmin etmək.
7. Xəstənin nəticəsini normal və ya abnormal kimi ayırmaq.
8. Avtomobilin yanacaq sərfiyyatını təxmin etmək.

Cavablar:
1. Regression
2. Classification
3. Classification
4. Regression
5. Classification
6. Regression
7. Classification
8. Regression
"""


# ============================================================
# 11. SINIF TAPŞIRIĞI — X və y-Nİ TAP
# ============================================================

"""
A)
    study_hours    result
    2              fail
    5              pass
    7              pass

B)
    house_area     price
    60             90000
    90             130000
    120            170000

Suallar:
1. A dataset-ində X nədir?
2. A dataset-ində y nədir?
3. A hansı problem növüdür?
4. B dataset-ində X nədir?
5. B dataset-ində y nədir?
6. B hansı problem növüdür?

Cavab:
A: X = study_hours, y = result, Classification.
B: X = house_area, y = price, Regression.
"""


# ============================================================
# 12. EV TAPŞIRIĞI — HW4
# ============================================================

"""
TASK 1 — PROBLEM NÖVÜNÜ SEÇ

Hər birini Classification və ya Regression kimi təsnif et.
Hər biri üçün səbəbini bir cümlə ilə yaz.

1. E-mail-in spam olub-olmadığını tapmaq.
2. Evin satış qiymətini təxmin etmək.
3. Şagirdin pass/fail nəticəsini təxmin etmək.
4. Sabahkı temperaturu proqnozlaşdırmaq.
5. Şəklin hansı heyvana aid olduğunu tapmaq.
6. Mağazanın gələn ay satış məbləğini təxmin etmək.
7. Bank əməliyyatını fraud / normal kimi ayırmaq.
8. Avtomobilin yanacaq sərfiyyatını təxmin etmək.
9. Müştərinin abunəliyini ləğv edib-etməyəcəyini tapmaq.
10. Məhsulun çatdırılma müddətini saatla təxmin etmək.
11. Mesajın pozitiv, neqativ və ya neytral olduğunu tapmaq.
12. Şagirdin imtahandan alacağı balı təxmin etmək.

TASK 2 — ÖZ NÜMUNƏLƏRİNİ YARAT

Özün:
- 3 Classification problemi.
- 3 Regression problemi.

Hər biri üçün yaz:
1. Problem nədir?
2. Feature (X) nə ola bilər?
3. Target (y) nədir?
4. Niyə Classification və ya Regression-dır?

TASK 3 — KODLA TƏCRÜBƏ

Dərsdəki iki kod nümunəsini işlət:
1. KNN Classification.
2. Linear Regression.

Sonra:
- Classification nümunəsində new_fruit çəkisini dəyiş.
- Regression nümunəsində new_student saatını dəyiş.
- Proqnozların necə dəyişdiyini müşahidə et.

TASK 4 — DÜŞÜNDÜRÜCÜ SUAL

Məktəb şagirdin dərs saatlarından istifadə edərək:
A) Onun imtahandan keçib-keçməyəcəyini tapmaq istəyir.
B) Onun neçə bal toplayacağını tapmaq istəyir.

Bu iki tapşırığın niyə fərqli ML problem növü olduğunu izah et.
"""


# ============================================================
# 13. DƏRSİN YEKUNU
# ============================================================

"""
ƏSAS FİKİRLƏR:

1. Classification və Regression Supervised Learning tapşırıqlarıdır.
2. Classification kateqoriya / sinif proqnozlaşdırır.
3. Regression ədədi qiymət proqnozlaşdırır.
4. Target-də 0 və 1 olması mütləq Regression demək deyil.
5. Problem növünü target-in mənası müəyyən edir.
6. KNeighborsClassifier — Classification nümunəsidir.
7. LinearRegression — Regression nümunəsidir.

YADDA SAXLA:
Classification = HANSI SİNİF?
Regression = NƏ QƏDƏR?

NÖVBƏTİ DƏRS:
TRAIN/TEST SPLIT, MODEL TRAINING və MODEL EVALUATION-A GİRİŞ
"""

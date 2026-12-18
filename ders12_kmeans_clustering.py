"""
DƏRS 12 — K-MEANS CLUSTERING
Machine Learning Module | Python + scikit-learn

Məqsəd
    Əvvəlcədən qrup adları verilməyəndə oxşar nümunələri qruplaşdırmaq,
    alınan qrupları izah etmək və yeni nümunəni bir qrupa aid etmək.

Dərsin gedişi
    1. K-Means və clustering anlayışları
    2. Kiçik nümunədə mərkəzlərin əl ilə hesablanması
    3. fit(), labels_, cluster_centers_ və predict()
    4. Seul datasetində scaling və saat profilləri
    5. k seçimi üçün inertia, elbow və silhouette
    6. Sinif tapşırıqları və Seul layihəsinin 09-cu hissəsinə keçid

Quraşdırma
    python -m pip install numpy pandas matplotlib scikit-learn
İşə salmaq
    python ders12_kmeans_clustering.py
    VS Code-da Python və Jupyter extension-ları ilə # %% hissələrini
    yuxarıdan aşağı ayrıca işə salmaq olar.

Dərsin ilk nümunəsi faylsız işləyir. Real data hissəsi üçün əvvəlki
layihədəki seoul_bike_ders.csv faylını bu Python faylı ilə eyni qovluğa qoy.
Interactive Window açırsansa, onun iş qovluğu da həmin qovluq olsun.
"""

# %%
# ============================================================
# PART 1 — IMPORTS VƏ PARAMETRLƏR
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_INIT = 10
N_CLUSTERS = 3
SHOW_PLOTS = True                  # Yalnız terminal nəticələri üçün False et.
TEST_SIZE = 0.20
CLUSTER_COLUMNS = ["hour", "temperature_c", "humidity_pct", "solar_mj_m2"]
K_VALUES = range(2, 7)
SILHOUETTE_SAMPLE_SIZE = 1200

script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CSV_PATH = script_dir / "seoul_bike_ders.csv"


# %%
# ============================================================
# PART 2 — K-MEANS NƏDİR?
# ============================================================

"""
Tutaq ki, velosiped kirayə sisteminin minlərlə saata aid məlumatı var.
Komanda müxtəlif saat profillərini görmək istəyir. Hansı saatların
bir-birinə oxşadığı barədə hazır cavab verilməyib.

Clustering — oxşar müşahidələri qruplaşdırmaq.
Cluster — bir-birinə oxşar hesab olunan müşahidələrdən ibarət qrup.
Centroid — qrupdakı nöqtələrin hər feature üzrə ortalaması.
k — modelə verdiyimiz qrup sayı. Məsələn, k=3 olduqda 3 mərkəz axtarılır.
X — saata, temperatura, rütubətə və günəş radiasiyasına aid ölçülər.

K-Means Unsupervised Learning alqoritmidir. Model fit(X) çağırışı ilə
mərkəzləri öyrənir. Daha sonra hər nöqtəyə bir cluster ID-si verir.
Məsələn, Cluster 1 öyrənilmiş qrupun adıdır. Eyni qrup, başqa model
işə salınanda Cluster 0 adını da ala bilər. Qrupları mənalandırmaq üçün
nömrələrinə yox, üzvlərinə və mərkəzlərinə baxırıq.

Oxşar görünən terminlər
    K-Means-də k     — neçə cluster qurulacağını göstərir.
    KNN-də k         — neçə qonşuya baxılacağını göstərir.
    K-fold CV-də k   — qiymətləndirmədə neçə fold olacağını göstərir.
    R² score        — regression proqnozlarını real ədədi y ilə müqayisə edir.
    Inertia         — K-Means qruplarının nə qədər yığcam olduğunu ölçür.

Layihədə high_demand=1 əvvəlcədən müəyyən edilən target-dir və həmin
saatda ən azı 1000 kirayə olduğunu bildirir. Cluster 1 isə yalnız seçilmiş
feature-lərə əsasən yaranan qrupdur. İkisi müxtəlif suallara cavab verir.
"""


# %%
# ============================================================
# PART 3 — K-MEANS NECƏ İŞLƏYİR? ƏL İLƏ HESABLA
# ============================================================

"""
Bir feature götürək: [2, 4, 8, 10]. k=2 seçirik.
Dərs üçün başlanğıc mərkəzləri 2 və 10 götürürük.

1. Hər nöqtəni ən yaxın mərkəzə ver.
   2 və 4 -> Mərkəz 2     |     8 və 10 -> Mərkəz 10
   Məsələn, 4-dən məsafələr |4 - 2| = 2 və |4 - 10| = 6-dır.

2. Hər qrupun mərkəzini yenilə.
   Sol qrup: (2 + 4) / 2 = 3. Sağ qrup: (8 + 10) / 2 = 9.

3. Yeni mərkəzlərlə yenidən qruplaşdır.
   Bölgü sabit qalır və mərkəzlər 3 və 9 olaraq qalır.

K-Means bu iki addımı növbə ilə təkrarlayır: ən yaxın mərkəzə ver,
sonra mərkəzləri yenilə. Kodda adətən k-means++ başlanğıc mərkəzlərini
seçir. Aşağıdakı nümunədə əl hesabı ilə eyni mərkəzləri özümüz veririk.

Bir neçə feature olduqda Euclidean məsafəsindən istifadə olunur.
İki feature üçün məsafə: sqrt((x1 - c1)**2 + (x2 - c2)**2).
Inertia: hər nöqtənin aid olduğu mərkəzə kvadrat məsafələrinin cəmi.
Bu nümunədə: (2 - 3)**2 + (4 - 3)**2 + (8 - 9)**2 + (10 - 9)**2 = 4.
"""

# X_small = np.array([[2.0], [4.0], [8.0], [10.0]])
# initial_centers = np.array([[2.0], [10.0]])

# small_model = KMeans(n_clusters=2, init=initial_centers, n_init=1)
# small_model.fit(X_small)

# print("\nPART 3 — ƏL HESABINI KODLA YOXLAYAQ")
# print("Nöqtələr:", X_small.ravel())
# print("Cluster ID-ləri:", small_model.labels_)
# print("Centroid-lər:", small_model.cluster_centers_.ravel())
# print("Inertia:", small_model.inertia_)


# %%
# ============================================================
# PART 4 — YENİ NÜMUNƏNİ QRUPA AİD ET
# ============================================================

"""
fit(X)               — X-dən mərkəzləri tapır və saxlayır.
labels_              — fit zamanı verilmiş sətirlərin cluster ID-ləri.
cluster_centers_     — öyrənilmiş mərkəzlərin koordinatları.
predict(X_new)       — verilən nöqtələri mövcud mərkəzlərə aid edir.
fit_predict(X)       — fit və həmin X-in cluster ID-lərini bir addımda verir.

Model fit olunandan sonra 5 nöqtəsini yoxlayaq. 5-dən mərkəz 3-ə
məsafə 2, mərkəz 9-a məsafə 4-dür. predict() yaxın mərkəzi seçəcək.
fit() təkrar çağırılmadığına görə mərkəzlər dəyişməyəcək.
"""

# new_point = np.array([[5.0]])
# new_cluster = small_model.predict(new_point)[0]

# print("\nPART 4 — YENİ NÜMUNƏ")
# print("Nümunə:", new_point[0, 0])
# print("Cluster ID:", new_cluster)
# print("Seçilən mərkəz:", small_model.cluster_centers_[new_cluster, 0])


# %%
# ============================================================
# PART 5 — SEUL DATASETİ VƏ SCALING
# ============================================================

"""
Sual: Rütubəti faizlə, günəş radiasiyasını MJ/m² ilə ölçürük.
Miqyaslar fərqlidirsə, böyük rəqəm aralığı olan feature məsafəyə
daha çox təsir edə bilər. StandardScaler hər feature-i train hissəsinin
ortalaması və standart kənarlaşması ilə standartlaşdırır.

Bu layihədə keçmiş saatlardan mərkəzləri öyrənib sonrakı saatları həmin
mərkəzlərə aid edirik. Ona görə xronoloji 80/20 bölgü işlədirik.
Yalnız mövcud məlumatı təsvir etdiyimiz clustering işində ayrıca train/test
bölgüsü şərt deyil. Burada sonrakı saatlar üzərində tətbiqi göstəririk.
"""

has_seoul_data = CSV_PATH.is_file()

print("\nPART 5 — SEUL DATASETİ")
if has_seoul_data:
    data = pd.read_csv(CSV_PATH)
    # Hazır CSV-də timestamp artan sıra ilə düzülüb.
    X = data[CLUSTER_COLUMNS]

    X_train, X_test = train_test_split(X, test_size=TEST_SIZE, shuffle=False)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Feature-lər:", CLUSTER_COLUMNS)
    print("Train və test ölçüsü:", X_train.shape, X_test.shape)
    print("Train-in ilk sətri (orijinal):", X_train.iloc[0].to_dict())
    print("Train-in ilk sətri (scaled):", X_train_scaled[0].round(2))
else:
    print("Seul nümunəsi üçün seoul_bike_ders.csv faylını .py ilə eyni qovluğa qoy.")
    print("Kiçik nümunə yuxarıda işləyir. CSV gələndə PART 5-dən davam et.")


# %%
# ============================================================
# PART 6 — MODELİ ÖYRƏT VƏ SONRAKI SAATLARI QRUPLA
# ============================================================

"""
n_clusters=3      — bu nümayiş üçün 3 qrup istəyirik.
init="k-means++"  — başlanğıc mərkəzlərini seçmək üçün istifadə olunan üsul.
n_init=10         — fərqli başlanğıclardan 10 cəhd edir. Ən aşağı inertia
                   verən nəticə saxlanılır.
random_state=42   — başlanğıcdakı təsadüfiliyi təkrar oluna bilən edir.
"""

if has_seoul_data:
    model = KMeans(
        n_clusters=N_CLUSTERS, init="k-means++",
        random_state=RANDOM_STATE, n_init=N_INIT,
    )
    model.fit(X_train_scaled)

    train_clusters = model.labels_
    test_clusters = model.predict(X_test_scaled)

    train_counts = pd.Series(train_clusters).value_counts().sort_index()
    test_counts = pd.Series(test_clusters).value_counts().sort_index()
    test_examples = data.loc[X_test.index, ["timestamp"]].copy()
    test_examples["cluster"] = test_clusters

    print("\nPART 6 — TRAIN VƏ TEST QRUPLARI")
    print("Train qrup sayları:", train_counts.to_dict())
    print("Test qrup sayları:", test_counts.to_dict())
    print("İlk 5 test saatı və cluster ID-si:")
    print(test_examples.head().to_string(index=False))


# %%
# ============================================================
# PART 7 — CLUSTER PROFİLİNİ OXU VƏ QRAFİKDƏ GÖR
# ============================================================

"""
Mərkəzdə temperaturun 0.9 olduğu deyiləndə scaled qiymət nəzərdə tutulur.
Dərsdə nəticəni °C, faiz, saat və MJ/m² ilə şərh etməliyik.
Train sətirlərini cluster ID-sinə görə qruplaşdırıb orijinal sütunların
ortalamasını çıxarırıq. İstəsək, scaler.inverse_transform() ilə modelin
mərkəzlərini də orijinal vahidlərə qaytara bilərik.

Qrafikdə 4 feature-dən 2-si göstərilir: temperatur və günəş radiasiyası.
Qruplar qrafikdə üst-üstə düşə bilər, çünki model saatı və rütubəti də görüb.
Model xam saat rəqəmini istifadə edir. Buna görə 23:00 və 00:00 real həyatda
qonşu olsa da, bu feature-də uzaqdır. Bu seçimin qruplara təsirini müzakirə et.
"""

if has_seoul_data:
    train_profiles = X_train.copy()
    train_profiles["cluster"] = train_clusters
    group_means = train_profiles.groupby("cluster")[CLUSTER_COLUMNS].mean()
    centers = pd.DataFrame(
        scaler.inverse_transform(model.cluster_centers_), columns=CLUSTER_COLUMNS
    )
    centers.index.name = "cluster"

    print("\nPART 7 — QRUP PROFİLLƏRİ (ORİJİNAL VAHİDLƏR)")
    print(group_means.round(2).to_string())
    warmest_cluster = group_means["temperature_c"].idxmax()
    sunniest_cluster = group_means["solar_mj_m2"].idxmax()
    print("Orta temperaturu ən yüksək qrup:", warmest_cluster)
    print("Orta günəş radiasiyası ən yüksək qrup:", sunniest_cluster)

    if SHOW_PLOTS:
        fig, ax = plt.subplots(figsize=(9, 5))
        for cluster, group in train_profiles.groupby("cluster"):
            ax.scatter(
                group["temperature_c"], group["solar_mj_m2"],
                s=10, alpha=0.25, label=f"Cluster {cluster}",
            )
        ax.scatter(
            centers["temperature_c"], centers["solar_mj_m2"],
            c="black", marker="X", s=160, label="Centroid",
        )
        ax.set_xlabel("Temperatur (°C)")
        ax.set_ylabel("Günəş radiasiyası (MJ/m²)")
        ax.set_title("Seulda saat profilləri — 4 feature-in 2D görünüşü")
        ax.legend()
        fig.tight_layout()
        plt.show()


# %%
# ============================================================
# PART 8 — k NECƏ SEÇİLİR? INERTIA, ELBOW VƏ SILHOUETTE
# ============================================================

"""
1. Inertia
   Hər nöqtənin öz centroid-inə olan kvadrat məsafəsini toplayır.
   Eyni datasetdə daha çox mərkəz seçmək inertia-nı adətən azaldır.
   Buna görə yalnız ən kiçik inertia-ya baxsaq, böyük k üstün görünəcək.

2. Elbow
   Fərqli k-lər üçün inertia əyrisini çəkirik. Xəta sürətlə azalırsa,
   sonra azalma xeyli zəifləyirsə, həmin döngə yaxşı namizəd ola bilər.
   Hər datasetdə aydın döngə alınmaya bilər.

3. Silhouette score
   Nöqtənin öz qrupuna yaxınlığını digər ən yaxın qrupla müqayisə edir.
   1-ə yaxın: qruplar yaxşı ayrılır. 0-a yaxın: sərhədlər qarışır.
   Mənfi: nöqtə orta hesabla başqa bir qrupa daha yaxın ola bilər.
   Dəyər -1 ilə 1 arasındadır. Bunun üçün ən azı 2 müşahidə edilmiş
   cluster lazımdır. Real sinif y-si əvəzinə cluster ID-lərini veririk.

Burada k=2-dən k=6-ya qədər namizədləri train-də müqayisə edirik.
Silhouette hesabı üçün train-dən eyni ölçüdə, təkrarlana bilən təsadüfi
alt nümunə götürürük. Seçimdə metriklərlə yanaşı hər qrupun nə dərəcədə
izah edilə bildiyinə baxırıq. Layihənin 09-cu hissəsində verilən k=3-dür.
"""

if has_seoul_data:
    print("\nPART 8 — FƏRQLİ k DƏYƏRLƏRİNİ MÜQAYİSƏ ET")
    k_results = []

    for k in K_VALUES:
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        candidate_labels = candidate.fit_predict(X_train_scaled)
        score = silhouette_score(
            X_train_scaled, candidate_labels,
            sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(X_train)),
            random_state=RANDOM_STATE,
        )
        k_results.append((k, candidate.inertia_, score))

    k_table = pd.DataFrame(k_results, columns=["k", "Inertia", "Silhouette"])
    print(k_table.round(3).to_string(index=False))

    if SHOW_PLOTS:
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
        left.plot(k_table["k"], k_table["Inertia"], marker="o")
        left.set(xlabel="k", ylabel="Inertia", title="Elbow qrafiki")
        right.plot(k_table["k"], k_table["Silhouette"], marker="o")
        right.set(xlabel="k", ylabel="Silhouette", title="Silhouette score")
        for axis in (left, right):
            axis.set_xticks(list(K_VALUES))
            axis.grid(alpha=0.25)
        fig.tight_layout()
        plt.show()


# %%
# ============================================================
# PART 9 — SİNİF TAPŞIRIQLARI VƏ LAYİHƏYƏ KEÇİD
# ============================================================

"""
TASK A — Əl hesabı
    Mərkəzlər 3 və 9-dursa, 7 hansı qrupa düşər? Əvvəl əl ilə həll et,
    sonra PART 4-də new_point dəyərini 7 ilə dəyiş və predict() ilə yoxla.

TASK B — k seçimi
    PART 6-da k=2 və k=4 sına. Hər sınaqda qrup saylarını və profilləri
    qeyd et. PART 8-in cədvəli ilə birlikdə bax. Sənə hansı bölgünü
    izah etmək daha asan oldu və niyə?

TASK C — Scaling
    3 qruplu modeli bir dəfə orijinal X_train ilə öyrət. PART 7-dəki qrup
    profillərini scaled modelin profilləri ilə müqayisə et. Eyni cluster
    nömrələrini tutuşdurmaq əvəzinə qrup üzvlərinə və orta ölçülərə bax.
    Raw və scaled inertia rəqəmləri fərqli miqyaslarda hesablanır.

TASK D — Seul layihəsinin 09-cu hissəsi
    Layihədə əvvəlcə scaled train və test X-dən CLUSTER_COLUMNS-u seç.
    Sonra 3 cluster olan model yarat, train-də fit et, train üçün labels_,
    test üçün predict() çağır. Qrup saylarını, ilk 5 test cluster ID-sini
    və orijinal vahidlərdə hər qrup üçün ortalamaları çap et.
    Qrup profilini 1–2 cümlə ilə izah et. Hava və saat üzrə oxşar görünən
    bir qrupun içində həm sıx, həm adi tələbatlı saatlar ola bilərmi?

Müəllim üçün cavab ipucları
    A. |7 - 3| = 4 və |7 - 9| = 2. Nöqtə mərkəzi 9 olan qrupa düşür.
    B. Metrikdəki dəyişiklik və qrupların izahı birlikdə əsaslandırılmalıdır.
    C. Miqyas dəyişəndə məsafələr dəyişə bilər, buna görə üzvlük də dəyişə bilər.
    D. Bəli. high_demand faktiki kirayə sayından gəlir. Model bu sütunu görmür.

Əsas mənbələr
    https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html
    https://doi.org/10.24432/C5F62R
"""

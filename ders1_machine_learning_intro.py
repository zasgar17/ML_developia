# # ============================================================
# # DƏRS 1 — MACHINE LEARNING-Ə GİRİŞ
# # LESSON 1 — INTRODUCTION TO MACHINE LEARNING
# # ============================================================
# #
# # Bu dərsin məqsədi:
# # Dərsin sonunda şagird:
# # 1. AI, ML və Deep Learning anlayışlarını sadə dildə izah edə biləcək.
# # 2. Machine Learning-in nə üçün istifadə olunduğunu nümunələrlə deyə biləcək.
# # 3. Data, feature, label, training, model və prediction sözlərini anlayacaq.
# # 4. Qayda əsaslı proqramla öyrənən model arasındakı fərqi görəcək.
# # 5. Python-da ilk sadə ML modelini işlədə biləcək.
# #
# # Tələblər:
# # - Python 3
# # - İlk nümunələr üçün əlavə kitabxana lazım deyil.
# # - ML modelinə aid nümunə üçün scikit-learn lazımdır:
# #   python -m pip install scikit-learn
# #
# # ============================================================
# # 1. ARTIFICIAL INTELLIGENCE NƏDİR?
# # ============================================================
# #
# # Artificial Intelligence (AI) — Süni İntellekt.
# # Kompüterlərin adətən insan zəkası tələb edən işləri görməsi
# # üçün istifadə olunan üsul və texnologiyaların ümumi adıdır.
# #
# # Nümunələr:
# # - Şəkildə insanı tanımaq
# # - Səsimizi mətnə çevirmək
# # - Mətn suallarına cavab vermək
# # - Marşrut seçmək
# # - Məhsul və videolar tövsiyə etmək
# #
# # Machine Learning (ML) — Maşın Öyrənməsi.
# # AI sahəsinin bir hissəsidir. Sistem məlumatlardan nümunələr
# # öyrənərək yeni məlumatlar haqqında proqnoz və ya qərar verir.
# #
# # Deep Learning — Dərin Öyrənmə.
# # Machine Learning-in çoxqatlı süni neyron şəbəkələrindən
# # istifadə edən bir hissəsidir.
# #
# # Sadə əlaqə:
# #
# # Artificial Intelligence
# #          |
# #          +---- Machine Learning
# #                     |
# #                     +---- Deep Learning
# #
# # Qeyd: Bu sxem ümumi anlayış əlaqəsini göstərir.
# #
# # ============================================================
# # 2. ML NƏ ÜÇÜN LAZIMDIR?
# # ============================================================
# #
# # Bəzi problemləri qaydalar yazaraq həll etmək asandır.
# # Məsələn: ədəd 10-dan böyükdürsə, "Böyükdür" çap et.
# #
# # Amma bəzi problemlərdə bütün qaydaları özümüz yazmaq çətindir.
# # Məsələn:
# # - Şəkildə pişiyin olub-olmadığını müəyyən etmək
# # - Spam mesajları ayırmaq
# # - Filmlərə marağı proqnozlaşdırmaq
# #
# # Bu hallarda çoxlu nümunə toplayıb modelə öyrənmək imkanı verə bilərik.
# #
# # ML özü-özünə sehrli şəkildə öyrənmir:
# # keyfiyyətli məlumat, düzgün qurulmuş təcrübə və yoxlama lazımdır.
# #
# # ============================================================
# # 3. QAYDA ƏSASLI PROQRAM VƏ MACHINE LEARNING
# # ============================================================
# #
# # Qayda əsaslı proqram:
# # Proqramçı qaydanı özü yazır.
# #
# # ML:
# # Modelə nümunələr verilir və model həmin nümunələrdəki əlaqələri
# # öyrənməyə çalışır.
# #
# # Məsələn, meyvəni ayırmaq:
# # Əvvəlcədən yazılmış qayda:
# # "Əgər rəng qırmızıdırsa, alma de."
# #
# # Problem: qırmızı çiyələk də var, yaşıl alma da var.
# # Təkcə bu qayda həmişə düzgün işləməyəcək.
# #
# # ML yanaşması:
# # Müxtəlif meyvələrin rəngi, çəkisi və növü barədə nümunələr
# # veririk. Model bu məlumatlardan istifadə edərək yeni meyvəni
# # təsnif etməyə çalışır.
# #
# # Vacib: Model də səhv edə bilər.
# #
# # ============================================================
# # 4. ƏSAS ANLAYIŞLAR
# # ============================================================
# #
# # DATASET:
# # Modelin öyrənməsi və ya yoxlanması üçün istifadə olunan məlumatlar.
# #
# # SAMPLE / ROW:
# # Dataset-də bir nümunə, məsələn, bir meyvə.
# #
# # FEATURE:
# # Nümunəni təsvir edən məlumat. Məsələn, meyvənin çəkisi və rəngi.
# #
# # LABEL / TARGET:
# # Öyrənmək istədiyimiz düzgün cavab. Məsələn, meyvənin növü.
# #
# # TRAINING:
# # Modelin verilən nümunələrdən əlaqələri öyrənməsi prosesi.
# #
# # MODEL:
# # Təlimdən sonra yeni məlumatlar üçün nəticə verən sistem.
# #
# # PREDICTION:
# # Modelin yeni məlumat haqqında verdiyi proqnoz.
# #
# # Sadə axın:
# #
# # Dataset -> Training -> Trained model -> New data -> Prediction
# #
# # ============================================================
# # 5. NÜMUNƏ DATASET
# # ============================================================

# fruits = [
#     {"weight": 150, "color": "red", "label": "apple"},
#     {"weight": 170, "color": "green", "label": "apple"},
#     {"weight": 20, "color": "red", "label": "cherry"},
#     {"weight": 25, "color": "red", "label": "cherry"},
# ]

# # Burada:
# # weight və color -> features
# # label           -> target / label
# #
# # Hər dictionary bir nümunəni təsvir edir.

# for fruit in fruits:
#     print(fruit)

# # Müzakirə:
# # 1. Hansı məlumatlar feature-dir?
# # 2. Hansı məlumat cavabdır (label)?
# # 3. Dataset-də neçə nümunə var?
# # 4. Bu qədər az nümunə ilə model həmişə düzgün öyrənə bilərmi?
# #
# # ============================================================
# # 6. İLK NÜMUNƏ: QAYDA ƏSASLI PROQRAM
# # ============================================================
# #
# # Bu ML modeli deyil. Sadəcə if/else qaydasıdır.
# # Məqsəd qayda əsaslı yanaşma ilə ML-i müqayisə etməkdir.

# def classify_by_rule(weight):
#     if weight > 100:
#         return "apple"
#     else:
#         return "cherry"


# print("\nRULE-BASED PROGRAM")
# print("Weight 150:", classify_by_rule(150))
# print("Weight 20:", classify_by_rule(20))

# # Düşün:
# # 1. Çəkisi 120 olan meyvə həmişə alma olacaq?
# # 2. Çəkisi 80 olan alma bu qaydada necə təsnif ediləcək?
# # 3. Qaydanın zəif tərəfi nədir?
# #
# # ============================================================
# # 7. İLK MACHINE LEARNING MODELİ — KNN
# # ============================================================
# #
# # KNN = K-Nearest Neighbors (K ən yaxın qonşu).
# #
# # Sadə fikir:
# # Yeni nümunəyə oxşar olan əvvəlki nümunələrə baxırıq.
# # Onların cavablarından istifadə edərək yeni nümunə üçün
# # proqnoz veririk.
# #
# # Bu nümunədə yalnız çəki feature-indən istifadə edirik.
# # Həqiqi meyvələri yalnız çəkiyə görə ayırmaq ideal deyil;
# # məqsəd ilk ML modelinin necə işlədiyini göstərməkdir.
# #
# # Quraşdırma:
# # Terminalda:
# # python -m pip install scikit-learn
# #
# # Aşağıdakı hissə scikit-learn quraşdırıldıqdan sonra işləyir.

# try:
#     from sklearn.neighbors import KNeighborsClassifier

#     # Feature-lər iki ölçülü siyahıda verilir:
#     # hər daxili siyahı bir nümunənin feature-ləridir.
#     X = [
#         [150],
#         [170],
#         [20],
#         [25],
#         [160],
#         [22],
#     ]

#     # y siyahısı hər nümunənin düzgün cavabını saxlayır.
#     y = [
#         "apple",
#         "apple",
#         "cherry",
#         "cherry",
#         "apple",
#         "cherry",
#     ]

#     # Model yaradırıq.
#     # n_neighbors=3 -> ən yaxın 3 nümunəyə baxır.
#     model = KNeighborsClassifier(n_neighbors=3)

#     # Modeli nümunələrdən öyrədirik.
#     model.fit(X, y)

#     # Yeni nümunə: çəkisi 155 olan meyvə.
#     new_fruit = [[50]]

#     # Modelin proqnozunu alırıq.
#     prediction = model.predict(new_fruit)

#     print("\nMACHINE LEARNING MODEL")
#     print("New fruit weight:", new_fruit[0][0])
#     print("Prediction:", prediction[0])

# except ImportError:
#     print("\nscikit-learn quraşdırılmayıb.")
#     print("Quraşdırmaq üçün: python -m pip install scikit-learn")

# # Vacib izah:
# # fit()      -> modelin öyrənməsi
# # predict()  -> yeni nümunə üçün proqnoz
# #
# # Modelin proqnozu mütləq həqiqət deyil.
# # Nəticə məlumatların keyfiyyətindən və seçilən feature-lərdən asılıdır.
# #
# # ============================================================
# # 8. ML PIPELINE NƏDİR?
# # ============================================================
# #
# # Pipeline — problemi həll etmək üçün addımların ardıcıllığıdır.
# #
# # 1. Problem müəyyən edilir.
# # 2. Məlumat toplanır.
# # 3. Məlumat yoxlanır və hazırlanır.
# # 4. Feature və target seçilir.
# # 5. Dataset train və test hissələrinə bölünür.
# # 6. Model train məlumatları ilə öyrədilir.
# # 7. Model test məlumatları ilə yoxlanılır.
# # 8. Nəticələr qiymətləndirilir.
# # 9. Lazım gələrsə model təkmilləşdirilir.
# #
# # Bu gün bütün addımları dərindən keçmirik.
# # Modul boyu hər addımı ayrıca öyrənəcəyik.
# #
# # ============================================================
# # 9. BİRLİKDƏ MÜZAKİRƏ ÜÇÜN SUALLAR
# # ============================================================
# #
# # 1. Telefon üzümüzü tanıyanda hansı məlumatdan istifadə edə bilər?
# # 2. Spam mesajları müəyyən etmək üçün hansı nümunələr lazımdır?
# # 3. Dataset-də feature və label nə ilə fərqlənir?
# # 4. Model niyə səhv proqnoz verə bilər?
# # 5. Qayda əsaslı proqramla ML arasında əsas fərq nədir?
# #
# # ============================================================
# # 10. MÜSTƏQİL TAPŞIRIQLAR
# # ============================================================
# #
# # TAPŞIRIQ 1 — FEATURE VƏ LABEL
# # Aşağıdakı problem üçün mümkün feature-ləri və label-i yazın:
# # Məqsəd: e-poçtun spam olub-olmadığını müəyyən etmək.
# #
# # TAPŞIRIQ 2 — DATASET QUR
# # Ən azı 5 heyvan haqqında məlumat saxlayan list yaradın.
# # Hər nümunədə:
# # - weight
# # - height
# # - animal_type
# # olsun.
# # Hansı sütunların feature, hansının label olduğunu qeyd edin.
# #
# # TAPŞIRIQ 3 — QAYDA ƏSASLI TƏSNİFAT
# # Temperaturu qəbul edən function yazın:
# # - temperatur 25 və ya daha yüksəkdirsə "Hot"
# # - əks halda "Not hot"
# # çap etsin.
# # Sonra bu qaydanın hansı hallarda kifayət etməyə biləcəyini yazın.
# #
# # TAPŞIRIQ 4 — MODELİ SINA
# # KNN kodunda yeni çəkilər yoxlayın:
# # [[30]], [[80]], [[165]]
# # Proqnozları müqayisə edin.
# # Niyə modelin nəticələri dataset-dən asılıdır?
# #
# # ============================================================
# # 11. EV TAPŞIRIĞI — ML GÜNDƏLİKDƏ
# # ============================================================
# #
# # 1. Gündəlik həyatda ML istifadə edən 3 tətbiq tapın.
# # 2. Hər tətbiqdə modelin hansı işi gördüyünü yazın.
# # 3. Hər biri üçün mümkün bir feature nümunəsi göstərin.
# # 4. Bir ML layihəsi ideyası fikirləşin:
# #    - Hansı problemi həll edəcək?
# #    - Hansı məlumatlar lazım olacaq?
# #    - Modelin verməsini istədiyiniz cavab nədir?
# #
# # İstəyə görə: öz ideyanız üçün 5-10 nümunədən ibarət kiçik
# # dataset-i kağızda və ya Python list-i daxilində hazırlayın.
# #
# # ============================================================
# # 12. QISA YEKUN
# # ============================================================
# #
# # - AI geniş sahədir; ML onun bir hissəsidir.
# # - ML modelləri məlumatlardan nümunələr öyrənir.
# # - Dataset nümunələrdən ibarətdir.
# # - Feature nümunəni təsvir edir.
# # - Label / target öyrənmək istədiyimiz cavabdır.
# # - Training modelin öyrənmə prosesidir.
# # - Prediction modelin yeni məlumat üçün verdiyi nəticədir.
# # - ML modeli səhv edə bilər; onu yoxlamaq vacibdir.
# #
# # ƏN VACİB FİKİR:
# # Data -> Training -> Model -> Prediction -> Evaluation
# #
# # ============================================================

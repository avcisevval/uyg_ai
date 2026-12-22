# Gebelikte Erken Risk Tarama Sistemi

Açıklanabilir makine öğrenmesi tabanlı karar destek sistemi.

**Hazırlayan:** Şevval Avcı

> ⚠️ Bu proje akademik bir çalışmadır. Tıbbi tanı koymaz, yalnızca ön tarama ve karar desteği amaçlıdır. Sağlığınızla ilgili kararlar için hekiminize danışın.

## Projede Ne Yapılıyor?

Rutin muayenede alınabilen ölçümlerle iki ayrı tahmin yapılıyor:

| Görev | Girdiler | Çıktı | Seçilen model |
|---|---|---|---|
| Anne sağlığı risk düzeyi | Yaş, büyük ve küçük tansiyon, kan şekeri, vücut sıcaklığı, nabız | Düşük / Orta / Yüksek | XGBoost |
| Gestasyonel diyabet (GDM) | Yaş, gebelik sayısı, BMI, ailede diyabet öyküsü | Var / Yok | Random Forest |

Model kararları SHAP ile açıklanıyor ve sonuçlar Streamlit arayüzünde gösteriliyor.

## İçindekiler

- [İş Akışı](#iş-akışı)
- [Veri Setleri](#veri-setleri)
- [Modeller](#modeller)
- [Sonuçlar](#sonuçlar)
- [Model Açıklamaları (SHAP)](#model-açıklamaları-shap)
- [Arayüz](#arayüz)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
- [Sınırlılıklar](#sınırlılıklar)

## İş Akışı

```mermaid
flowchart LR
    A[Ham veri] --> B[Veri analizi]
    B --> C[Temizlik]
    C --> D[Tabakalı bölme<br>%80 / %20]
    D --> E[CV içinde ölçekleme,<br>SMOTE ve Grid Search]
    E --> F[Model seçimi]
    F --> G[Test]
    G --> H[SHAP ve arayüz]
    classDef v fill:#ede9fe,stroke:#7c3aed,color:#111827
    class A,B,C,D,E,F,G,H v
```

Veri sızıntısını azaltmak için tekrarlar bölmeden önce silindi. Ölçekleme ve SMOTE yalnızca çapraz doğrulamanın eğitim katlarına uygulandı. Test verisi model seçiminde kullanılmadı.

## Veri Setleri

| Veri seti | Ham kayıt | Silinen | Temiz kayıt | Eğitim / Test |
|---|---|---|---|---|
| [Maternal Health Risk (UCI)](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) | 1014 | 562 tekrar, 1 hatalı nabız | 451 | 360 / 91 |
| [Gestational Diabetes (Kaggle)](https://www.kaggle.com/datasets/rasooljader/gestational-diabetes) | 1012 | 94 tekrar | 918 | 734 / 184 |

İki veri setinde de eksik değer yok. GDM modelinde BMI kullanıldığı için kilo ve boy girdiden çıkarıldı.

### Sınıf dağılımı (ham veri)

<p align="center">
  <img src="reports/figures/maternal_countplot.png" alt="Anne sağlığı sınıf dağılımı" width="49%">
  <img src="reports/figures/gdm_countplot.png" alt="GDM sınıf dağılımı" width="49%">
</p>

### Korelasyon

<p align="center">
  <img src="reports/figures/maternal_heatmap.png" alt="Anne sağlığı korelasyon haritası" width="49%">
  <img src="reports/figures/gdm_heatmap.png" alt="GDM korelasyon haritası" width="49%">
</p>

Anne sağlığında hedefle en ilişkili özellik kan şekeri, GDM'de ise ailede diyabet öyküsü ve BMI.

## Modeller

| Model | Neden seçildi? |
|---|---|
| Lojistik Regresyon | Basit ve yorumlanabilir temel model |
| Gaussian Naive Bayes | Hızlı olasılıksal referans |
| Random Forest | Doğrusal olmayan ilişkileri yakalar |
| XGBoost | Tablo verisinde güçlü |
| MLP | Sinir ağı yaklaşımını karşılaştırmak için |

Hiperparametreler `GridSearchCV` ile 5 katlı, 3 tekrarlı tabakalı çapraz doğrulamada arandı. Seçim ölçütü anne sağlığında macro F1, GDM'de F1.

| Seçilen model | Parametreler | Dengesizlik yöntemi |
|---|---|---|
| XGBoost (anne sağlığı) | 100 ağaç, derinlik 2, öğrenme oranı 0.05 | SMOTE |
| Random Forest (GDM) | 400 ağaç, derinlik 5, min. yaprak 1 | Yok |

## Sonuçlar

### Anne sağlığı risk düzeyi (test, n=91)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (seçilen)** | 0.692 | 0.606 | 0.608 | 0.603 | 0.783 |
| Random Forest | 0.703 | 0.615 | 0.622 | 0.614 | 0.762 |
| MLP | 0.725 | 0.694 | 0.630 | 0.634 | 0.774 |
| Naive Bayes | 0.626 | 0.542 | 0.503 | 0.503 | 0.788 |
| Lojistik Regresyon | 0.670 | 0.615 | 0.605 | 0.609 | 0.764 |

MLP testte daha yüksek skor verdi, ancak model seçimi çapraz doğrulamaya göre yapıldığı için XGBoost korundu.

### GDM tahmini (test, n=184)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (seçilen)** | 0.832 | 0.625 | 0.610 | 0.617 | 0.819 |
| MLP | 0.821 | 0.611 | 0.537 | 0.571 | 0.813 |
| XGBoost | 0.832 | 0.639 | 0.561 | 0.597 | 0.814 |
| Lojistik Regresyon | 0.821 | 0.618 | 0.512 | 0.560 | 0.821 |
| Naive Bayes | 0.788 | 0.521 | 0.610 | 0.562 | 0.802 |

### Model karşılaştırma

<p align="center">
  <img src="reports/figures/maternal_model_karsilastirma.png" alt="Anne sağlığı model karşılaştırma" width="49%">
  <img src="reports/figures/gdm_model_karsilastirma.png" alt="GDM model karşılaştırma" width="49%">
</p>

### ROC eğrileri

<p align="center">
  <img src="reports/figures/maternal_roc.png" alt="Anne sağlığı ROC" width="49%">
  <img src="reports/figures/gdm_roc.png" alt="GDM ROC" width="49%">
</p>

> Anne sağlığı ROC grafiği mikro ortalamadır, tablodaki ROC-AUC ise macro ortalamadır. Bu yüzden değerler farklıdır.

### Karışıklık matrisleri

<p align="center">
  <img src="reports/figures/maternal_confusion_matrices.png" alt="Anne sağlığı karışıklık matrisleri" width="90%">
</p>

<p align="center">
  <img src="reports/figures/gdm_confusion_matrices.png" alt="GDM karışıklık matrisleri" width="90%">
</p>

XGBoost yüksek riskli hiçbir kaydı düşük risk olarak tahmin etmedi. En zayıf olduğu yer orta risk sınıfı.

## Model Açıklamaları (SHAP)

SHAP, her özelliğin tahmini hangi yönde ve ne kadar etkilediğini gösterir. Nedensellik göstermez.

### Anne sağlığı (XGBoost)

En etkili özellikler: kan şekeri, sistolik tansiyon, vücut sıcaklığı.

<p align="center">
  <img src="reports/figures/maternal_shap_onem.png" alt="Anne sağlığı özellik önemi" width="49%">
  <img src="reports/figures/maternal_shap_high_risk.png" alt="Yüksek risk SHAP dağılımı" width="49%">
</p>

<p align="center">
  <img src="reports/figures/maternal_shap_waterfall.png" alt="Örnek yüksek risk tahmini" width="60%">
</p>

### GDM (Random Forest)

En etkili özellikler: ailede diyabet öyküsü ve BMI.

<p align="center">
  <img src="reports/figures/gdm_shap_onem.png" alt="GDM özellik önemi" width="49%">
  <img src="reports/figures/gdm_shap_beeswarm.png" alt="GDM SHAP dağılımı" width="49%">
</p>

<p align="center">
  <img src="reports/figures/gdm_shap_waterfall.png" alt="Örnek GDM tahmini" width="60%">
</p>

## Arayüz

`app.py` üç bölümden oluşur:

1. **Anne sağlığı modülü:** Kan şekeri mg/dL, sıcaklık °C olarak girilir; arka planda mmol/L ve °F'a çevrilir.
2. **GDM modülü:** BMI boy ve kilodan otomatik hesaplanır.
3. **Model performansı ve SHAP:** Karşılaştırma, ROC ve SHAP grafikleri.

## Klasör Yapısı

```
├── app.py              # Streamlit arayüzü
├── data/
│   ├── raw/            # Ham veri setleri
│   └── processed/      # Eğitim ve test dosyaları
├── models/             # Kaydedilmiş modeller (.joblib)
├── notebooks/          # Analiz, ön işleme, modelleme, SHAP
├── reports/            # Sonuç tabloları ve grafikler
├── src/
└── requirements.txt
```

## Kurulum ve Çalıştırma

Proje Windows üzerinde Python 3.12 ile geliştirildi.

```bash
git clone https://github.com/avcisevval/uyg_ai.git
cd uyg_ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` içinde Windows'a özel bir paket (`pywinpty`) var. Başka bir işletim sisteminde kurarken o satırı silmeniz gerekebilir.

## Notebook Sırası

Sonuçları baştan üretmek için `notebooks/` klasöründekileri sırayla çalıştırın:

1. `01_eda_maternal`, `02_eda_gdm`: veri analizi
2. `03_preprocessing_maternal`, `04_preprocessing_gdm`: ön işleme ve veri bölme
3. `05_modeling_maternal`, `06_modeling_gdm`: model eğitimi ve test
4. `07_shap_analysis`: SHAP grafikleri

## Sınırlılıklar

- Veri setleri küçük ve dış doğrulama yapılmadı.
- Anne sağlığında orta risk sınıfı zayıf tahmin ediliyor (recall 0.19).
- GDM modeli test setindeki pozitif vakaların yaklaşık %39'unu kaçırıyor.
- Eğitim verisinin aralığı dışındaki değerlerde (örneğin 6 mmol/L, yani yaklaşık 108 mg/dL altındaki kan şekeri) sonuçlar güvenilir değildir.

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

# =========================================================
# SAYFA AYARLARI
# =========================================================
st.set_page_config(
    page_title="Gebelikte Erken Risk Tarama Sistemi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# ÖZEL CSS — LACİVERT / MOR MODERN KLİNİK TEMA
# =========================================================
st.markdown(
    """
    <style>
    /* Ana arka plan: derin lacivertten gece moruna yumuşak geçiş */
    .stApp {
        background: linear-gradient(135deg, #090D1F 0%, #111536 52%, #1C1338 100%);
        color: #F8FAFC;
    }

    /* Tüm genel metinleri beyaz tut */
    html, body, [class*="css"], label, p, span, div {
        color: #F8FAFC;
    }

    /* Sol kenar çubuğu */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1026 0%, #171233 100%);
        border-right: 1px solid rgba(167, 139, 250, 0.22);
    }

    /* Başlıklar */
    h1, h2, h3 {
        color: #FFFFFF !important;
        letter-spacing: -0.02em;
    }

    /* Üst hero kartı */
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.92), rgba(76, 29, 149, 0.45));
        border: 1px solid rgba(167, 139, 250, 0.32);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(124, 58, 237, 0.28);
        border: 1px solid rgba(196, 181, 253, 0.45);
        color: #EDE9FE;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.75rem;
    }

    /* Girdi kutuları */
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div > div {
        background-color: #151B3B !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(139, 92, 246, 0.38) !important;
        border-radius: 10px !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #1E254D !important;
        color: #FFFFFF !important;
        border-color: rgba(139, 92, 246, 0.3) !important;
    }

    /* Ana aksiyon butonu */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6D28D9 0%, #4F46E5 100%);
        color: #FFFFFF !important;
        border: 1px solid rgba(196, 181, 253, 0.4);
        border-radius: 12px;
        padding: 0.65rem 1.8rem;
        font-weight: 600;
        font-size: 0.98rem;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 24px rgba(109, 40, 217, 0.38);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #7C3AED 0%, #6366F1 100%);
        border-color: #DDD6FE;
        transform: translateY(-1px);
    }

    /* Birim dönüşüm bilgi şeridi */
    .conversion-bar {
        background: rgba(15, 23, 42, 0.65);
        border-left: 3px solid #8B5CF6;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin: 0.5rem 0 1.1rem 0;
        font-size: 0.9rem;
        color: #E2E8F0;
    }

    /* Sonuç kartları */
    .result-card {
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin: 0.8rem 0 1rem 0;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
    }
    .result-high {
        background: rgba(127, 29, 29, 0.38);
        border: 1px solid #EF4444;
        border-left: 6px solid #EF4444;
    }
    .result-mid {
        background: rgba(120, 53, 15, 0.32);
        border: 1px solid #F59E0B;
        border-left: 6px solid #F59E0B;
    }
    .result-low {
        background: rgba(6, 78, 59, 0.35);
        border: 1px solid #10B981;
        border-left: 6px solid #10B981;
    }
    .result-label {
        font-size: 1.25rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }
    .result-detail {
        font-size: 0.92rem;
        color: #E2E8F0;
        margin: 0.25rem 0 0 0;
    }

    /* Metrik kutuları */
    div[data-testid="stMetric"] {
        background: rgba(21, 27, 59, 0.78);
        border: 1px solid rgba(139, 92, 246, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #CBD5E1 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Kırmızı tıbbi uyarı kutusu */
    .medical-warning {
        background: rgba(127, 29, 29, 0.28);
        border: 1px solid rgba(239, 68, 68, 0.65);
        border-left: 4px solid #EF4444;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.84rem;
        color: #FEE2E2;
        line-height: 1.45;
    }
    .warning-icon {
        color: #EF4444;
        font-weight: 800;
        margin-right: 0.35rem;
    }

    /* Sekme görünümü */
    button[data-baseweb="tab"] {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        border-bottom-color: #8B5CF6 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL VE YARDIMCI FONKSİYONLAR
# =========================================================
@st.cache_resource
def model_yukle(yol):
    pipe = joblib.load(yol)
    return pipe.named_steps["clf"]


def c_to_f(c):
    return c * 1.8 + 32.0


def mgdl_to_mmol(mgdl):
    return mgdl / 18.0182


def bmi_hesapla(kilo_kg, boy_cm):
    boy_m = boy_cm / 100.0
    return kilo_kg / (boy_m ** 2)


# =========================================================
# SOL MENÜ (SIDEBAR)
# =========================================================
st.sidebar.markdown("## 🩺 Karar Destek Sistemi")
st.sidebar.caption("Açıklanabilir Makine Öğrenmesi Platformu")
st.sidebar.markdown("---")

modul = st.sidebar.radio(
    "Modül Seçimi",
    [
        "Anne Sağlığı Riski (XGBoost)",
        "Gestasyonel Diyabet (Random Forest)",
        "Model Performansı & SHAP",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div class="medical-warning">
        <span class="warning-icon">▲</span><strong>Tıbbi Uyarı</strong><br>
        Bu sistem akademik karar destek ve ön tarama amaçlıdır.
        Kesin tıbbi tanı koymaz! Nihai sonuç için hekiminize danışınız.
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 1) ANNE SAĞLIĞI RİSKİ — XGBoost
# =========================================================
if modul == "Anne Sağlığı Riski (XGBoost)":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Modül 01 · XGBoost · 3 Sınıf</div>
            <div class="hero-title">Anne Sağlığı Risk Düzeyi Tahmini</div>
            <div class="hero-sub">
                Klinik değerleri Türkiye standartlarında (°C, mg/dL, mmHg) girin.
                Sistem arka planda veri setinin eğitim ölçütlerine (°F, mmol/L) otomatik dönüştürür.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Yaş", min_value=10, max_value=70, value=28, step=1)
        systolic = st.number_input("Büyük Tansiyon / Sistolik (mmHg)", min_value=60, max_value=220, value=120, step=1)
    with col2:
        diastolic = st.number_input("Küçük Tansiyon / Diastolik (mmHg)", min_value=40, max_value=140, value=80, step=1)
        bs_mgdl = st.number_input("Kan Şekeri (mg/dL)", min_value=50.0, max_value=400.0, value=110.0, step=1.0)
    with col3:
        temp_c = st.number_input("Vücut Sıcaklığı (°C)", min_value=35.0, max_value=42.0, value=36.8, step=0.1, format="%.1f")
        heart_rate = st.number_input("Nabız (atım/dk)", min_value=40, max_value=180, value=76, step=1)

    bs_mmol = mgdl_to_mmol(bs_mgdl)
    temp_f = c_to_f(temp_c)

    st.markdown(
        f"""
        <div class="conversion-bar">
            <strong>Arka Plan Ölçüt Dönüşümü:</strong>&nbsp;&nbsp;
            Kan Şekeri: <strong>{bs_mgdl:.0f} mg/dL → {bs_mmol:.2f} mmol/L</strong>
            &nbsp;&nbsp;|&nbsp;&nbsp;
            Vücut Sıcaklığı: <strong>{temp_c:.1f} °C → {temp_f:.1f} °F</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Risk Analizini Başlat", type="primary"):
        model_yolu = "models/maternal_xgboost.joblib"
        if not os.path.exists(model_yolu):
            st.error(f"Model dosyası bulunamadı: `{model_yolu}`")
        else:
            model = model_yukle(model_yolu)
            X_input = pd.DataFrame([{
                "Age": age,
                "SystolicBP": systolic,
                "DiastolicBP": diastolic,
                "BS": bs_mmol,
                "BodyTemp": temp_f,
                "HeartRate": heart_rate,
            }])

            probas = model.predict_proba(X_input)[0]
            pred_idx = int(np.argmax(probas))
            siniflar = ["Düşük Risk (Low Risk)", "Orta Risk (Mid Risk)", "Yüksek Risk (High Risk)"]
            kart_sinifi = ["result-low", "result-mid", "result-high"][pred_idx]
            ikon = ["●", "▲", "▲"][pred_idx]

            st.markdown(
                f"""
                <div class="result-card {kart_sinifi}">
                    <div class="result-label">{ikon} Tahmin: {siniflar[pred_idx]}</div>
                    <div class="result-detail">Model güven düzeyi: <strong>%{probas[pred_idx]*100:.1f}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if pred_idx == 1:
            st.markdown(
                """
                <div class="medical-warning" style="margin: 0.75rem 0 1rem 0;">
                    <span class="warning-icon">▲</span><strong>Klinik Uyarı (Orta Risk):</strong>
                    Bulgular sınırda, doktora danışınız.
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            p1, p2, p3 = st.columns(3)
            p1.metric("Düşük Risk", f"%{probas[0]*100:.1f}")
            p2.metric("Orta Risk", f"%{probas[1]*100:.1f}")
            p3.metric("Yüksek Risk", f"%{probas[2]*100:.1f}")

            st.markdown("### Kararın Açıklaması (SHAP Waterfall)")
            explainer = shap.TreeExplainer(model)
            sv = explainer(X_input)

            fig, _ = plt.subplots(figsize=(8.2, 4.2))
            shap.plots.waterfall(sv[0, :, pred_idx], show=False)
            plt.title(f"Seçilen Sınıf İçin Özellik Katkısı: {siniflar[pred_idx]}", fontweight="bold", pad=16)
            st.pyplot(fig)
            plt.close(fig)

# =========================================================
# 2) GESTASYONEL DİYABET (GDM) — Random Forest
# =========================================================
elif modul == "Gestasyonel Diyabet (Random Forest)":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Modül 02 · Random Forest · İKİLİ Sınıf</div>
            <div class="hero-title">Gestasyonel Diyabet (GDM) Risk Tahmini</div>
            <div class="hero-sub">
                Hasta bilgilerini girin. Vücut Kitle İndeksi (BMI) girilen boy ve kilo
                değerlerinden otomatik olarak hesaplanarak modele iletilir.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Yaş", min_value=15, max_value=55, value=30, step=1)
        pregnancy_no = st.number_input("Gebelik Sayısı", min_value=1, max_value=15, value=2, step=1)
        heredity_label = st.selectbox("Ailede Diyabet Öyküsü", ["Yok", "Var"])
        heredity = 1 if heredity_label == "Var" else 0
    with col2:
        kilo = st.number_input("Kilo (kg)", min_value=35.0, max_value=180.0, value=70.0, step=0.5)
        boy = st.number_input("Boy (cm)", min_value=130.0, max_value=210.0, value=165.0, step=0.5)
        bmi = bmi_hesapla(kilo, boy)
        st.markdown(
            f"""
            <div class="conversion-bar">
                <strong>Otomatik Hesaplanan BMI:</strong>&nbsp; <strong>{bmi:.1f} kg/m²</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("GDM Risk Analizini Başlat", type="primary"):
        model_yolu = "models/gdm_random_forest.joblib"
        if not os.path.exists(model_yolu):
            st.error(f"Model dosyası bulunamadı: `{model_yolu}`")
        else:
            model = model_yukle(model_yolu)
            X_input = pd.DataFrame([{
                "Age": age,
                "Pregnancy No": pregnancy_no,
                "BMI": bmi,
                "Heredity": heredity,
            }])

            probas = model.predict_proba(X_input)[0]
            pred_idx = int(np.argmax(probas))

            if pred_idx == 1:
                st.markdown(
                    f"""
                    <div class="result-card result-high">
                        <div class="result-label">▲ Tahmin: GDM Riski VAR</div>
                        <div class="result-detail">Model güven düzeyi: <strong>%{probas[1]*100:.1f}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card result-low">
                        <div class="result-label">● Tahmin: GDM Riski YOK</div>
                        <div class="result-detail">Model güven düzeyi: <strong>%{probas[0]*100:.1f}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        if bmi > 30:
            st.markdown(
                f"""
                <div class="medical-warning" style="margin: 0.75rem 0 1rem 0;">
                    <span class="warning-icon">▲</span><strong>Klinik Uyarı (Yüksek BMI):</strong>
                    Hesaplanan BMI değeri <strong>{bmi:.1f} kg/m²</strong> (30'un üzerinde).
                    Model çıktısından bağımsız olarak, yüksek BMI nedeniyle hekim kontrolü önerilir.
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2 = st.columns(2)
            p1.metric("GDM Yok", f"%{probas[0]*100:.1f}")
            p2.metric("GDM Var", f"%{probas[1]*100:.1f}")

            st.markdown("### Kararın Açıklaması (SHAP Waterfall)")
            explainer = shap.TreeExplainer(model)
            sv = explainer(X_input)[:, :, 1]

            fig, _ = plt.subplots(figsize=(8.2, 4.2))
            shap.plots.waterfall(sv[0], show=False)
            plt.title("GDM Var Sınıfı İçin Özellik Katkısı", fontweight="bold", pad=16)
            st.pyplot(fig)
            plt.close(fig)

# =========================================================
# 3) MODEL PERFORMANSI & SHAP GÖRSELLERİ
# =========================================================
else:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Rapor & Doğrulama</div>
            <div class="hero-title">Model Performansı ve SHAP Görselleri</div>
            <div class="hero-sub">
                Eğitim aşamasında üretilen değerlendirme grafikleri ve küresel açıklanabilirlik çıktıları.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["Anne Sağlığı Riski (Maternal)", "Gestasyonel Diyabet (GDM)"])

    with tab1:
        gorseller_maternal = [
            ("Model Karşılaştırma", "reports/figures/maternal_model_karsilastirma.png"),
            ("ROC Eğrileri", "reports/figures/maternal_roc.png"),
            ("SHAP Özellik Önemi", "reports/figures/maternal_shap_onem.png"),
            ("SHAP Beeswarm — High Risk", "reports/figures/maternal_shap_high_risk.png"),
        ]
        for baslik, yol in gorseller_maternal:
            if os.path.exists(yol):
                st.markdown(f"#### {baslik}")
                st.image(yol, use_container_width=True)

    with tab2:
        gorseller_gdm = [
            ("Model Karşılaştırma", "reports/figures/gdm_model_karsilastirma.png"),
            ("ROC Eğrileri", "reports/figures/gdm_roc.png"),
            ("SHAP Özellik Önemi", "reports/figures/gdm_shap_onem.png"),
            ("SHAP Beeswarm — GDM Var", "reports/figures/gdm_shap_beeswarm.png"),
        ]
        for baslik, yol in gorseller_gdm:
            if os.path.exists(yol):
                st.markdown(f"#### {baslik}")
                st.image(yol, use_container_width=True)
import streamlit as st
import joblib
import re
import string

st.set_page_config(page_title="AI News Verifier", page_icon="🕵️‍♂️", layout="centered")

st.markdown(f"""
    <style>
    /* Ana Arka Plan */
    .stApp {{
        background-color: #f2d5d2
    }}
    
    /* Bilgi Kutusu Özelleştirme (Mavi yerine lila tonu) */
    div.stAlert {{
        background-color: #e2d0d5;
        color: #4a4a4a;
        border: none;
        border-radius: 15px;
    }}

    /* Metin Alanı (Input Box) */
    .stTextArea textarea {{
        background-color: #ffffff;
        border: 2px solid #efd2ce;
        border-radius: 15px;
    }}

    /* Analiz Butonu (Pastel Kırmızı/Pembe tonu) */
    .stButton>button {{
        width: 100%;
        border-radius: 25px;
        height: 3.5em;
        background-color: #c43359;
        color: white;
        font-weight: bold;
        border: none;
        transition: 0.3s;
    }}
    
    /* Buton Üzerine Gelince (Pastel Sarı/Bej tonu) */
    .stButton>button:hover {{
        background-color: #efd2ce;
        color: #c43359;
        border: 2px solid #c43359;
    }}

    /* Başlık ve Alt Başlık Renkleri */
    h1, h2, h3 {{
        color: #4a4a4a;
    }}

    /* Başarı (Gerçek Haber) Kutusu - Pastel Yeşil */
    .element-container div.stSuccess {{
        background-color: #c5d6c7;
        color: #2e4a31;
        border-radius: 15px;
    }}
            
     [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #c43359 !important;
    }

    [data-testid="stSidebar"] .stText, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {
        color: #6b4a52 !important; 
        font-weight: 500;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource 
def model_yukle():
    model = joblib.load('haber_modeli.pkl')
    tfidf = joblib.load('tfidf_vektor.pkl')
    return model, tfidf

try:
    model, tfidf = model_yukle()
except:
    st.error("Model dosyaları bulunamadı! Lütfen önce egitim.py çalıştır.")

def temizle(metin):
    metin = str(metin).lower()
    metin = re.sub(f"[{re.escape(string.punctuation)}]", "", metin)
    return metin

st.title("🕵️‍♂️ AI Destekli Sahte Haber Doğrulama")
st.markdown("---")

st.write('<div style="background-color:#e2d0d5; padding:15px; border-radius:15px; color:#4a4a4a; margin-bottom:20px;">'
         'Analiz etmek istediğiniz haber metnini aşağıdaki kutuya yapıştırın.'
         '</div>', unsafe_allow_html=True)

haber_girisi = st.text_area("", height=250, placeholder="Haber metnini buraya giriniz...")

if st.button("🔍 ANALİZ ET"):
    if haber_girisi.strip():
        with st.spinner('Yapay Zeka analiz ediyor...'):
            temiz_metin = temizle(haber_girisi)
            vektor = tfidf.transform([temiz_metin])
            
            tahmin = model.predict(vektor)[0]
            olasilik = model.predict_proba(vektor)
            guven_skoru = max(olasilik[0]) * 100

            st.markdown("### Analiz Sonucu")
            
            if tahmin == 1:
                st.balloons() 
                st.success(f"### ✅ GERÇEK HABER")
                st.metric(label="Güven Oranı", value=f"%{guven_skoru:.2f}")
            else:
                st.error(f"### 🚨 SAHTE (FAKE) HABER OLABİLİR")
                st.metric(label="Şüphe Oranı", value=f"%{guven_skoru:.2f}")
    else:
        st.warning("Lütfen bir metin girin!")


with st.sidebar:
    st.title("📊 Model Başarımı")
    st.sidebar.write("Accuracy: %92")
    st.sidebar.write("F1-Score: %92")
    st.image('confusion_matrix.png', caption='Model Karışıklık Matrisi')
st.markdown("---")
st.caption("Nisanur - Bilgisayar Mühendisliği Proje Ödevi | 2026")
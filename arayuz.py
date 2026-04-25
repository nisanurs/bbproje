import streamlit as st
import joblib
import re
import string
import os

st.set_page_config(page_title="AI News Verifier", page_icon="🕵️‍♂️", layout="centered")

# CSS - Hataları giderilmiş hali
st.markdown(f"""
    <style>
    .stApp {{ background-color: #f2d5d2; }}
    div.stAlert {{ background-color: #e2d0d5; color: #4a4a4a; border-radius: 15px; }}
    .stTextArea textarea {{ background-color: #ffffff; border-radius: 15px; }}
    .stButton>button {{ width: 100%; border-radius: 25px; background-color: #c43359; color: white; font-weight: bold; }}
    h1, h2, h3 {{ color: #4a4a4a; }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: #c43359 !important; }}
    [data-testid="stSidebar"] .stText, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {{ color: #6b4a52 !important; font-weight: 500; }}
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource 
def model_yukle():
    # Burası önemli: Yollar models/ ile başlıyor
    model = joblib.load('models/haber_modeli.pkl')
    tfidf = joblib.load('models/tfidf_vektor.pkl')
    return model, tfidf

try:
    model, tfidf = model_yukle()
except Exception as e:
    st.error(f"Model dosyaları bulunamadı! Lütfen önce egitim.py çalıştır. Hata: {e}")

def temizle(metin):
    metin = str(metin).lower()
    metin = re.sub(f"[{re.escape(string.punctuation)}]", "", metin)
    return metin

st.title("🕵️‍♂️ AI Destekli Sahte Haber Doğrulama")

haber_girisi = st.text_area("Haber Metni", label_visibility="collapsed", height=250, placeholder="Haber metnini buraya giriniz...")

if st.button("🔍 ANALİZ ET"):
    if haber_girisi.strip():
        with st.spinner('Analiz ediliyor...'):
            temiz_metin = temizle(haber_girisi)
            vektor = tfidf.transform([temiz_metin])
            tahmin = model.predict(vektor)[0]
            olasilik = model.predict_proba(vektor)
            guven_skoru = max(olasilik[0]) * 100

            if tahmin == 1:
                st.balloons()
                st.success(f"### ✅ GERÇEK HABER (%{guven_skoru:.2f})")
            else:
                st.error(f"### 🚨 SAHTE (FAKE) HABER OLABİLİR (%{guven_skoru:.2f})")
    else:
        st.warning("Lütfen metin girin!")

with st.sidebar:
    st.title("📊 Model Başarımı")
    st.write("Accuracy: %92")
    st.write("F1-Score: %92")
    if os.path.exists('models/confusion_matrix.png'):
        st.image('models/confusion_matrix.png', caption='Model Karışıklık Matrisi')

st.caption("Nisanur - Bilgisayar Mühendisliği | 2026")
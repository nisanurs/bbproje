# Yapay Zeka Destekli Sahte Haber Tespit Sistemi

| **Hazırlayan** | Nisanur Sütçü |
| **Ders** | Bulut Bilişim ve Yapay Zeka Teknolojileri |
| 2026 |

---

## 1. Projenin Amacı ve Kapsamı (Goal & Scope)
Bu projenin temel amacı, internet üzerindeki bilgi kirliliğiyle mücadele etmek adına haber metinlerini analiz eden ve bu haberlerin doğruluğunu tahmin eden bir yapay zeka sistemi geliştirmektir. Proje kapsamında, kullanıcıların haber metinlerini yapıştırabileceği kullanıcı dostu bir web arayüzü sunulacak ve arka planda çalışan makine öğrenmesi modelleri ile metnin **"Gerçek" (Real)** veya **"Sahte" (Fake)** olma olasılığı hesaplanacaktır.

## 2. Veri Setleri (Datasets)
Modelin eğitimi için iki temel ve güvenilir kaynak birleştirilerek geniş bir veri havuzu oluşturulmuştur:

* **Fake and Real News Dataset (Kaggle):** Dünya genelinden toplanmış binlerce gerçek ve sahte haber içeriği.
* **LIAR Dataset:** Politik söylemlerin doğruluk derecelerini içeren akademik bir veri seti.
* **Ön İşleme:** Metinler üzerinde küçük harfe dönüştürme, noktalama işaretlerini temizleme ve anlamsız kelimelerin (*stop-words*) ayıklanması gibi NLP teknikleri uygulanmıştır.

## 3. Yöntem ve Teknoloji (Methodology)
Projede metin verilerini sayısal ifadelere dönüştürmek için **TF-IDF (Term Frequency-Inverse Document Frequency)** yöntemi kullanılmıştır. Sınıflandırma algoritması olarak **Logistic Regression (Lojistik Regresyon)** tercih edilmiştir.

* **N-gram Analizi:** Tekli ve ikili kelime grupları (*unigrams & bigrams*) analiz edilerek bağlamsal doğruluk artırılmıştır.
* **Model Başarımı:** Yapılan testler sonucunda model **%92 Accuracy** ve **%92 F1-Score** başarısına ulaşmıştır.


## 4. Teknik Araçlar (Tech Stack)
* **Dil:** Python
* **Kütüphaneler:** * `Scikit-learn` (Makine Öğrenmesi)
    * `Pandas` (Veri İşleme)
    * `Joblib` (Model Saklama)
    * `Matplotlib` / `Seaborn` (Görselleştirme)
* **Arayüz:** `Streamlit` (Web tabanlı kullanıcı arayüzü)
* **Versiyon Kontrolü:** GitHub

## 5. Beklenen Çıktılar (Expected Outcomes)
* Haber metnini saniyeler içinde analiz eden fonksiyonel bir web uygulaması.
* Modelin hata payını gösteren **Karışıklık Matrisi (Confusion Matrix)** grafiği.
* Gerçek zamanlı **"Güven Skoru"** hesaplama özelliği.


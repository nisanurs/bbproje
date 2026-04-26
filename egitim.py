"""
egitim.py
=========
Sahte Haber Tespiti — Model Eğitim Pipeline'ı

Veri setleri:
  - Fake and Real News Dataset (data/True.csv, data/Fake.csv)
  - LIAR Dataset               (data/train.tsv)

Çıktılar (models/ klasörüne):
  - haber_modeli.pkl       : Eğitilmiş LogisticRegression modeli
  - tfidf_vektor.pkl       : Fit edilmiş TfidfVectorizer
  - performans_raporu.txt  : Accuracy / Precision / Recall / F1
  - confusion_matrix.png   : Isı haritası
  - metriks.json           : Sayısal metrikler (arayüz tarafından okunur)
"""

import os
import re
import json
import string

import joblib
import matplotlib
matplotlib.use("Agg")          # GUI gerektirmez
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# ── Sabitler ──────────────────────────────────────────────────────────────────
MODELS_DIR   = "models"
DATA_DIR     = "data"
RANDOM_STATE = 42
TEST_SIZE    = 0.2

LIAR_COLS = [
    "id", "label_text", "statement", "subject",
    "speaker", "job", "state", "party",
    "barely_true", "false", "half_true",
    "mostly_true", "pants_on_fire", "context",
]
LIAR_LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 0,
    "barely-true": 0,
    "false": 0,
    "pants-fire": 0,
}


# ── Yardımcı Sınıflar ─────────────────────────────────────────────────────────

class MetinOnIsleyici:
    """
    Ham haber metnini makine öğrenmesi için hazırlar.

    Adımlar
    -------
    1. Küçük harfe çevirme
    2. Noktalama temizleme
    3. Fazla boşluk kaldırma

    Not: İngilizce stop-word eleme TfidfVectorizer içinde yapılır;
    bu sınıf dil-bağımsız tutulmuştur.
    """

    def __init__(self) -> None:
        self._noktalama_tablo = str.maketrans("", "", string.punctuation)

    def temizle(self, metin: str) -> str:
        """
        Tek bir metni temizler.

        Parameters
        ----------
        metin : str
            Ham haber metni.

        Returns
        -------
        str
            Temizlenmiş metin.

        Time Complexity
        ---------------
        O(n) — n: karakter sayısı
        """
        metin = str(metin).lower()
        metin = metin.translate(self._noktalama_tablo)
        metin = re.sub(r"\s+", " ", metin).strip()
        return metin

    def toplu_temizle(self, seri: pd.Series) -> pd.Series:
        """
        Pandas Series üzerinde vektörize temizlik uygular.

        Parameters
        ----------
        seri : pd.Series
            Temizlenecek metin serisi.

        Returns
        -------
        pd.Series
            Temizlenmiş metin serisi.

        Time Complexity
        ---------------
        O(n * m) — n: satır sayısı, m: ortalama metin uzunluğu
        """
        return seri.map(self.temizle)


class VeriYukleyici:
    """
    Desteklenen veri setlerini yükleyip birleştirir.

    Parameters
    ----------
    data_dir : str
        Veri dosyalarının bulunduğu dizin.
    """

    def __init__(self, data_dir: str = DATA_DIR) -> None:
        self.data_dir = data_dir

    def _kaggle_yukle(self) -> pd.DataFrame | None:
        """
        Fake and Real News Dataset'i yükler (True.csv + Fake.csv).

        Returns
        -------
        pd.DataFrame veya None
            Yüklenirse birleşik DataFrame; dosya yoksa None.
        """
        true_yol = os.path.join(self.data_dir, "True.csv")
        fake_yol = os.path.join(self.data_dir, "Fake.csv")
        if not (os.path.exists(true_yol) and os.path.exists(fake_yol)):
            print("⚠️  Kaggle veri seti bulunamadı, atlanıyor.")
            return None
        df_gercek = pd.read_csv(true_yol)
        df_sahte  = pd.read_csv(fake_yol)
        df_gercek["label"] = 1
        df_sahte["label"]  = 0
        return pd.concat([df_gercek, df_sahte])[["text", "label"]]

    def _liar_yukle(self) -> pd.DataFrame | None:
        """
        LIAR Dataset'i yükler (train.tsv).

        Returns
        -------
        pd.DataFrame veya None
            Yüklenirse etiketlenmiş DataFrame; dosya yoksa None.
        """
        tsv_yol = os.path.join(self.data_dir, "train.tsv")
        if not os.path.exists(tsv_yol):
            print("⚠️  LIAR veri seti bulunamadı, atlanıyor.")
            return None
        df = pd.read_csv(tsv_yol, sep="\t", names=LIAR_COLS, header=None)
        df["label"] = df["label_text"].map(LIAR_LABEL_MAP)
        df = df.rename(columns={"statement": "text"})
        return df[["text", "label"]].dropna()

    def yukle(self) -> pd.DataFrame:
        """
        Tüm veri kaynaklarını yükleyip tek DataFrame'e birleştirir.

        Returns
        -------
        pd.DataFrame
            'text' ve 'label' sütunlarından oluşan birleşik veri seti.

        Raises
        ------
        RuntimeError
            Hiçbir veri dosyası bulunamazsa fırlatılır.
        """
        parcalar = []
        for yukleyici in [self._kaggle_yukle, self._liar_yukle]:
            sonuc = yukleyici()
            if sonuc is not None:
                parcalar.append(sonuc)

        if not parcalar:
            raise RuntimeError(
                f"'{self.data_dir}' dizininde hiçbir veri dosyası bulunamadı. "
                "True.csv/Fake.csv veya train.tsv dosyalarından en az biri gerekli."
            )

        df = pd.concat(parcalar, ignore_index=True).dropna(subset=["text", "label"])
        print(f"✅ Toplam {len(df):,} örnek yüklendi "
              f"({df['label'].sum():,} gerçek / {(df['label']==0).sum():,} sahte).")
        return df


class ModelEgitici:
    """
    TF-IDF vektörizasyon + Logistic Regression pipeline'ını yönetir.

    Parameters
    ----------
    max_features : int
        TF-IDF maksimum özellik sayısı.
    ngram_range  : tuple
        N-gram aralığı (min, max).
    max_iter     : int
        Lojistik regresyon maksimum iterasyon sayısı.
    """

    def __init__(
        self,
        max_features: int = 10_000,
        ngram_range: tuple = (1, 2),
        max_iter: int = 1_000,
    ) -> None:
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            sublinear_tf=True,      # log(tf+1) — sık kelimeleri dengeler
        )
        self.model = LogisticRegression(
            class_weight="balanced",
            max_iter=max_iter,
            solver="lbfgs",
            n_jobs=-1,
        )
        self._egitildi = False

    def egit(self, X_train, y_train) -> None:
        """
        Vektörizer ve modeli eğitim verisi üzerinde fit eder.

        Parameters
        ----------
        X_train : iterable of str
            Eğitim metinleri.
        y_train : array-like
            Eğitim etiketleri (0/1).
        """
        print("Vektörizasyon yapılıyor...")
        X_vec = self.tfidf.fit_transform(X_train)
        print("Model eğitiliyor...")
        self.model.fit(X_vec, y_train)
        self._egitildi = True

    def tahmin_et(self, metinler):
        """
        Metin listesi için sınıf tahmini döndürür.

        Parameters
        ----------
        metinler : iterable of str
            Tahmin yapılacak metinler.

        Returns
        -------
        np.ndarray
            Tahmin edilen etiketler.
        """
        X_vec = self.tfidf.transform(metinler)
        return self.model.predict(X_vec)

    def olasilik_tahmin(self, metinler):
        """
        Her sınıf için olasılık matrisi döndürür.

        Parameters
        ----------
        metinler : iterable of str

        Returns
        -------
        np.ndarray, shape (n_samples, 2)
        """
        X_vec = self.tfidf.transform(metinler)
        return self.model.predict_proba(X_vec)


class PerformansRaporlayici:
    """
    Model tahminlerinden metrik ve görseller üretir.

    Parameters
    ----------
    cikti_dizini : str
        Rapor ve görsellerin kaydedileceği dizin.
    """

    def __init__(self, cikti_dizini: str = MODELS_DIR) -> None:
        self.cikti = cikti_dizini
        os.makedirs(cikti_dizini, exist_ok=True)

    def rapor_olustur(self, y_gercek, y_tahmin) -> dict:
        """
        Accuracy, Precision, Recall ve F1 metriklerini hesaplar;
        metin raporu ve JSON dosyasına kaydeder.

        Parameters
        ----------
        y_gercek  : array-like  — Gerçek etiketler
        y_tahmin  : array-like  — Tahmin edilen etiketler

        Returns
        -------
        dict
            {'accuracy', 'precision', 'recall', 'f1'} anahtarlı sözlük.
        """
        metriks = {
            "accuracy":  round(accuracy_score(y_gercek, y_tahmin) * 100, 2),
            "precision": round(precision_score(y_gercek, y_tahmin, zero_division=0) * 100, 2),
            "recall":    round(recall_score(y_gercek, y_tahmin, zero_division=0) * 100, 2),
            "f1":        round(f1_score(y_gercek, y_tahmin, zero_division=0) * 100, 2),
        }

        # Metin raporu
        rapor_yol = os.path.join(self.cikti, "performans_raporu.txt")
        with open(rapor_yol, "w", encoding="utf-8") as f:
            f.write("=== SAHTE HABER TESPİT MODELİ — PERFORMANS RAPORU ===\n\n")
            f.write(classification_report(
                y_gercek, y_tahmin,
                target_names=["Sahte (0)", "Gerçek (1)"]
            ))
            f.write("\n--- Özet ---\n")
            for k, v in metriks.items():
                f.write(f"{k.capitalize():<12}: %{v}\n")

        # JSON (arayüz tarafından okunur)
        json_yol = os.path.join(self.cikti, "metriks.json")
        with open(json_yol, "w", encoding="utf-8") as f:
            json.dump(metriks, f, ensure_ascii=False, indent=2)

        print(f"📈 Accuracy: %{metriks['accuracy']}  |  "
              f"F1: %{metriks['f1']}  |  "
              f"Precision: %{metriks['precision']}  |  "
              f"Recall: %{metriks['recall']}")
        return metriks

    def karisiklik_matrisi_kaydet(self, y_gercek, y_tahmin) -> None:
        """
        Karışıklık matrisini ısı haritası olarak kaydeder.

        Parameters
        ----------
        y_gercek : array-like
        y_tahmin : array-like
        """
        cm = confusion_matrix(y_gercek, y_tahmin)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="RdPu",
            xticklabels=["Sahte", "Gerçek"],
            yticklabels=["Sahte", "Gerçek"],
            ax=ax,
        )
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek Sınıf")
        ax.set_title("Karışıklık Matrisi")
        fig.tight_layout()
        kayit_yolu = os.path.join(self.cikti, "confusion_matrix.png")
        fig.savefig(kayit_yolu, dpi=150)
        plt.close(fig)
        print(f"📊 Karışıklık matrisi kaydedildi → {kayit_yolu}")


# ── Ana Pipeline ──────────────────────────────────────────────────────────────

def main() -> None:
    """
    Tam eğitim pipeline'ını sırasıyla çalıştırır:
      1. Veri yükleme
      2. Ön işleme
      3. Eğitim / test ayrımı
      4. Model eğitimi
      5. Değerlendirme ve kaydetme
    """
    print("=" * 50)
    print("  SAHTE HABER TESPİT MODELİ — EĞİTİM BAŞLIYOR")
    print("=" * 50)

    # 1. Veri
    yukleyici = VeriYukleyici(DATA_DIR)
    df = yukleyici.yukle()

    # 2. Ön işleme
    onisleyici = MetinOnIsleyici()
    print("Metinler temizleniyor...")
    df["text"] = onisleyici.toplu_temizle(df["text"])

    # 3. Bölme
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    print(f"Eğitim: {len(X_train):,}  |  Test: {len(X_test):,}")

    # 4. Eğitim
    egitici = ModelEgitici()
    egitici.egit(X_train, y_train)

    # 5. Değerlendirme
    y_tahmin = egitici.tahmin_et(X_test)
    raporlayici = PerformansRaporlayici(MODELS_DIR)
    raporlayici.rapor_olustur(y_test, y_tahmin)
    raporlayici.karisiklik_matrisi_kaydet(y_test, y_tahmin)

    # 6. Model kaydetme
    joblib.dump(egitici.model, os.path.join(MODELS_DIR, "haber_modeli.pkl"))
    joblib.dump(egitici.tfidf,  os.path.join(MODELS_DIR, "tfidf_vektor.pkl"))
    print(f"💾 Model ve vektörizer '{MODELS_DIR}/' dizinine kaydedildi.")
    print("✅ Eğitim tamamlandı!")


if __name__ == "__main__":
    main()
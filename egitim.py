import pandas as pd
import re
import string
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Klasörleri otomatik oluştur (Yoksa hata vermesin)
os.makedirs('models', exist_ok=True)

def temizle(metin):
    metin = str(metin).lower()
    metin = re.sub(f"[{re.escape(string.punctuation)}]", "", metin)
    return metin

print("Veriler hazırlanıyor...")

# Verileri oku (data/ klasöründen)
df1_true = pd.read_csv('data/True.csv')
df1_fake = pd.read_csv('data/Fake.csv')
df1_true['label'] = 1
df1_fake['label'] = 0
data1 = pd.concat([df1_true, df1_fake])[['text', 'label']]

cols = ['id', 'label_text', 'statement', 'subject', 'speaker', 'job', 'state', 'party', 'barely_true', 'false', 'half_true', 'mostly_true', 'pants_on_fire', 'context']
liar_df = pd.read_csv('data/train.tsv', sep='\t', names=cols, header=None)
liar_map = {'true': 1, 'mostly-true': 1, 'false': 0, 'pants-fire': 0, 'barely-true': 0, 'half-true': 0}
liar_df['label'] = liar_df['label_text'].map(liar_map)
liar_df = liar_df.rename(columns={'statement': 'text'})
data2 = liar_df[['text', 'label']].dropna()

df = pd.concat([data1, data2], ignore_index=True)
df['text'] = df['text'].apply(temizle)

# Eğitim
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words='english')
X = tfidf.fit_transform(df['text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Model eğitiliyor...")
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Kayıtlar (Hepsi models/ içine)
y_pred = model.predict(X_test)
rapor = classification_report(y_test, y_pred)
with open('models/performans_raporu.txt', 'w') as f:
    f.write(rapor)

plt.figure(figsize=(8,6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
plt.savefig('models/confusion_matrix.png') 

joblib.dump(model, 'models/haber_modeli.pkl')
joblib.dump(tfidf, 'models/tfidf_vektor.pkl')

print("✅ Her şey hazır!")
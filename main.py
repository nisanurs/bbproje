import pandas as pd
import re
import string

def on_isleme(metin):
    # 1. Küçük harfe çevirme 
    metin = metin.lower()
    # 2. Noktalama işaretlerini temizleme 
    metin = re.sub(f"[{re.escape(string.punctuation)}]", "", metin)
    # 3. Fazla boşlukları temizleme
    metin = metin.strip()
    return metin

# Verileri oku
gercek = pd.read_csv('True.csv')
sahte = pd.read_csv('Fake.csv')

print("Veriler başarıyla yüklendi!")
import pandas as pd

# CSV dosyasını oku
# Kendi kullanıcı adını ve tam yolu kontrol etmeyi unutma
# Sadece dosya adını yazmak yeterli (klasör içinde olduğun için)
df = pd.read_csv("superlig_2014_2024.csv") # senin dosya adı

# Kullanacağımız kolonlar
columns_to_keep = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    "HS", "AS",
    "HST", "AST",
    "HC", "AC",
    "HY", "AY",
    "HR", "AR",
    "B365H", "B365D", "B365A"
]

df = df[columns_to_keep]

# Kolonları Türkçeleştirelim
df = df.rename(columns={
    "Date": "Tarih",
    "HomeTeam": "EvSahibi",
    "AwayTeam": "Deplasman",
    "FTHG": "EvGol",
    "FTAG": "DepGol",
    "FTR": "MacSonucu",
    "HS": "EvSut",
    "AS": "DepSut",
    "HST": "EvIsabetliSut",
    "AST": "DepIsabetliSut",
    "HC": "EvKorner",
    "AC": "DepKorner",
    "HY": "EvSariKart",
    "AY": "DepSariKart",
    "HR": "EvKirmiziKart",
    "AR": "DepKirmiziKart",
    "B365H": "OranEv",
    "B365D": "OranBeraberlik",
    "B365A": "OranDep"
})

# Tarih formatı
df["Tarih"] = pd.to_datetime(df["Tarih"], dayfirst=True, errors="coerce")

# Eksikleri temizle
df = df.dropna()

# Yeni feature üretelim
df["GolFarki"] = df["EvGol"] - df["DepGol"]
df["ToplamGol"] = df["EvGol"] + df["DepGol"]
df["ToplamSut"] = df["EvSut"] + df["DepSut"]

# 0 ile bölme hatası önlemesi
df["EvSutIsabetOrani"] = df["EvIsabetliSut"] / df["EvSut"].replace(0, 1)
df["DepSutIsabetOrani"] = df["DepIsabetliSut"] / df["DepSut"].replace(0, 1)

# Temiz CSV olarak kaydet
df.to_csv("superlig_model_ready_clean.csv", index=False)

# Kontrol için ilk 5 satır
print("Model için veri hazır ✅")
print(df.head())
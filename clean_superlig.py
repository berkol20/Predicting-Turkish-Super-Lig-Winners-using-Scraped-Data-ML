import pandas as pd


df = pd.read_csv("superlig_2014_2024.csv") 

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

#Türkçe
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


df["Tarih"] = pd.to_datetime(df["Tarih"], dayfirst=True, errors="coerce")


df = df.dropna()

df["GolFarki"] = df["EvGol"] - df["DepGol"]
df["ToplamGol"] = df["EvGol"] + df["DepGol"]
df["ToplamSut"] = df["EvSut"] + df["DepSut"]

df["EvSutIsabetOrani"] = df["EvIsabetliSut"] / df["EvSut"].replace(0, 1)
df["DepSutIsabetOrani"] = df["DepIsabetliSut"] / df["DepSut"].replace(0, 1)


df.to_csv("superlig_model_ready_clean.csv", index=False)


print("Model için veri hazır ")
print(df.head())
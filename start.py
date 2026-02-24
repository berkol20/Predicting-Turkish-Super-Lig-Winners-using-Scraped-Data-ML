import pandas as pd

seasons = [
    "1415","1516","1617","1718","1819",
    "1920","2021","2122","2223","2324"
]

dfs = []

for season in seasons:
    url = f"https://www.football-data.co.uk/mmz4281/{season}/T1.csv"
    print("Çekiliyor:", url)

    try:
        df = pd.read_csv(url)
        df["Season"] = season
        dfs.append(df)
        print("✔ Başarılı:", season)
    except Exception as e:
        print("❌ Hata:", season, e)

if dfs:
    data = pd.concat(dfs, ignore_index=True)
    data.to_csv("superlig_2014_2024.csv", index=False)
    print("🎉 Tüm sezonlar indirildi.")
else:
    print("Hiç veri indirilemedi.")
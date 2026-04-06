import pandas as pd
import joblib

try:
    model = joblib.load("superlig_tahmin_modeli.pkl")
    df = pd.read_csv("superlig_final_features.csv")
    
    ozellikler = [
        'B365H', 'B365D', 'B365A', 
        'F_HG', 'F_AG', 'F_HST', 'F_AST', 
        'F_HPts', 'F_APts', 
        'Home_Attack_Eff', 'Away_Attack_Eff', 'Form_Diff'
    ]
except FileNotFoundError:
    print("HATA: Gerekli dosyalar (pkl veya csv) bulunamadı!")
    print("Lütfen önce feature_engineering.py ve train_model.py dosyalarını çalıştırın.")
    exit()

def akilli_tahmin():
    print("\n" + "="*50)
    print("   SÜPER LİG GELİŞMİŞ AKILLI TAHMİN SİSTEMİ (V2)   ")
    print("="*50)
    
    mevcut_takimlar = sorted(df['HomeTeam'].unique())
    print("\nVeri Setindeki Mevcut Takımlar:")
    for i in range(0, len(mevcut_takimlar), 3):
        satir = mevcut_takimlar[i:i+3]
        print("  ".join("{:<18}".format(t) for t in satir))

    print("\n" + "-"*50)
    ev_sahibi_input = input("Ev Sahibi Takım: ").strip()
    deplasman_input = input("Deplasman Takım: ").strip()

    def takim_dogrula(isim):
        for t in mevcut_takimlar:
            if t.lower() == isim.lower():
                return t
        return None

    ev_sahibi = takim_dogrula(ev_sahibi_input)
    deplasman = takim_dogrula(deplasman_input)

    if ev_sahibi and deplasman:
        try:
            h_data = df[df['HomeTeam'] == ev_sahibi].iloc[-1]
            a_data = df[df['AwayTeam'] == deplasman].iloc[-1]

            yeni_mac = pd.DataFrame([[
                h_data['B365H'], h_data['B365D'], h_data['B365A'], 
                h_data['F_HG'], a_data['F_AG'], 
                h_data['F_HST'], a_data['F_AST'],
                h_data['F_HPts'], a_data['F_APts'],
                h_data['Home_Attack_Eff'], a_data['Away_Attack_Eff'],
                (h_data['F_HPts'] - a_data['F_APts'])
            ]], columns=ozellikler)

            tahmin = model.predict(yeni_mac)[0]
            olasiliklar = model.predict_proba(yeni_mac)[0]

            sonuc_sozlugu = {'H': 'Ev Sahibi Kazanır', 'D': 'Beraberlik', 'A': 'Deplasman Kazanır'}
            
            print("\n" + "★"*50)
            print(f" ANALİZ EDİLEN: {ev_sahibi} vs {deplasman}")
            print(f" TAHMİN: {sonuc_sozlugu[tahmin]}")
            print("-" * 50)
            print(f" YAPAY ZEKA OLASILIKLARI:")
            print(f"  Ev Sahibi: %{olasiliklar[2]*100:.1f}")
            print(f"  Beraberlik: %{olasiliklar[1]*100:.1f}")
            print(f"  Deplasman: %{olasiliklar[0]*100:.1f}")
            print("★"*50 + "\n")

        except Exception as e:
            print(f"\nVeri işlenirken bir hata oluştu: {e}")
    else:
        print("\nHATA: Takım ismi listede bulunamadı! Lütfen listedeki yazımı kontrol edin.")

if __name__ == "__main__":
    akilli_tahmin()
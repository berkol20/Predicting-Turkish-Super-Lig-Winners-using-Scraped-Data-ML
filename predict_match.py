import pandas as pd
import joblib

model = joblib.load("superlig_tahmin_modeli.pkl")

def mac_tahmin_et():
    print("\n--- SÜPER LİG MAÇ TAHMİN SİSTEMİ ---")
    
    
    h_odds = float(input("Ev Sahibi Oranı (B365H): "))
    d_odds = float(input("Beraberlik Oranı (B365D): "))
    a_odds = float(input("Deplasman Oranı (B365A): "))
    
    h_goal = float(input("Ev Sahibi Son 5 Maç Gol Ortalaması: "))
    a_goal = float(input("Deplasman Son 5 Maç Gol Ortalaması: "))
    
    h_shot = float(input("Ev Sahibi Son 5 Maç Şut Ortalaması: "))
    a_shot = float(input("Deplasman Son 5 Maç Şut Ortalaması: "))
    
    h_st = float(input("Ev Sahibi Son 5 Maç İsabetli Şut Ortalaması: "))
    a_st = float(input("Deplasman Son 5 Maç İsabetli Şut Ortalaması: "))
    
    h_corn = float(input("Ev Sahibi Son 5 Maç Korner Ortalaması: "))
    a_corn = float(input("Deplasman Son 5 Maç Korner Ortalaması: "))

    yeni_mac = pd.DataFrame([[
        h_odds, d_odds, a_odds, 
        h_goal, a_goal, 
        h_shot, a_shot, 
        h_st, a_st, 
        h_corn, a_corn
    ]], columns=['B365H', 'B365D', 'B365A', 'Form_AtilanGol', 'Form_YenilenGol', 
                 'Form_Sut', 'Form_RakipSut', 'Form_IsabetliSut', 'Form_RakipIsabetliSut', 
                 'Form_Korner', 'Form_RakipKorner'])

    
    tahmin = model.predict(yeni_mac)[0]
    olasiliklar = model.predict_proba(yeni_mac)[0]

    sonuc_haritasi = {'H': 'Ev Sahibi Kazanır', 'D': 'Beraberlik', 'A': 'Deplasman Kazanır'}
    
    print("\n" + "="*30)
    print(f"TAHMİN: {sonuc_haritasi[tahmin]}")
    print(f"Olasılıklar: Ev: %{olasiliklar[2]*100:.1f} | Beraberlik: %{olasiliklar[1]*100:.1f} | Dep: %{olasiliklar[0]*100:.1f}")
    print("="*30)

if __name__ == "__main__":
    mac_tahmin_et()
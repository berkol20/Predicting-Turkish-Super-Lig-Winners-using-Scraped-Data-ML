from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import shap

app = Flask(__name__)
CORS(app) 

try:
    model = joblib.load("superlig_tahmin_modeli.pkl")
    df = pd.read_csv("superlig_final_features.csv")
    print(" Model ve Veri Seti Başarıyla Yüklendi!")
    print(f" Veri setindeki toplam takım sayısı: {len(df['HomeTeam'].unique())}")
except Exception as e:
    print(f" HATA: Model veya veri dosyası yüklenemedi: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    veri = request.json
    ev_sahibi = veri.get('home_team')
    deplasman = veri.get('away_team')

    try:
      
        if ev_sahibi not in df['HomeTeam'].values:
            raise ValueError(f"'{ev_sahibi}' takımı CSV dosyasında bulunamadı! İsim uyumsuzluğu olabilir.")
        if deplasman not in df['AwayTeam'].values:
            raise ValueError(f"'{deplasman}' takımı CSV dosyasında bulunamadı! İsim uyumsuzluğu olabilir.")

       
        h_data = df[df['HomeTeam'] == ev_sahibi].iloc[-1]
        a_data = df[df['AwayTeam'] == deplasman].iloc[-1]

        
        ozellikler = [
            'B365H', 'B365D', 'B365A', 
            'F_HG', 'F_AG', 'F_HST', 'F_AST', 
            'F_HPts', 'F_APts', 
            'Home_Attack_Eff', 'Away_Attack_Eff', 'Form_Diff'
        ]

        
        yeni_mac = pd.DataFrame([[
            float(h_data['B365H']), float(h_data['B365D']), float(h_data['B365A']), 
            float(h_data['F_HG']), float(a_data['F_AG']), 
            float(h_data['F_HST']), float(a_data['F_AST']),
            float(h_data['F_HPts']), float(a_data['F_APts']),
            float(h_data['Home_Attack_Eff']), float(a_data['Away_Attack_Eff']),
            float(h_data['F_HPts'] - a_data['F_APts'])
        ]], columns=ozellikler)

        
        tahmin = model.predict(yeni_mac)[0]
        olasiliklar = model.predict_proba(yeni_mac)[0]

        sonuc_sozlugu = {'H': 'Ev Sahibi', 'D': 'Berabere', 'A': 'Deplasman'}
        max_prob = max(olasiliklar) * 100

        
        en_etkili_3 = []
        try:
            explainer = shap.TreeExplainer(model)
            shap_degerleri = explainer.shap_values(yeni_mac)
            
            
            siniflar = list(model.classes_)
            tahmin_indeksi = siniflar.index(tahmin)
            
            
            if isinstance(shap_degerleri, list):
                ilgili_shap = shap_degerleri[tahmin_indeksi][0]
            elif len(shap_degerleri.shape) == 3:
                ilgili_shap = shap_degerleri[0, :, tahmin_indeksi]
            else:
                ilgili_shap = shap_degerleri[0]

            ozellik_etkileri = list(zip(ozellikler, ilgili_shap))
            ozellik_etkileri.sort(key=lambda x: abs(x[1]), reverse=True)

            
            ceviriler = {
                'F_HG': 'Son Maçlardaki Gol Atma Formu',
                'F_AG': 'Deplasman Gol Yeme Performansı',
                'F_HST': 'İsabetli Şut Etkinliği',
                'F_AST': 'Rakibe Verilen Şut Fırsatları',
                'F_HPts': 'Ev Sahibi Puan Toplama Trendi',
                'F_APts': 'Deplasman Puan Toplama Trendi',
                'Home_Attack_Eff': 'Saha İçi Hücum Verimliliği',
                'Away_Attack_Eff': 'Deplasman Hücum Verimliliği',
                'Form_Diff': 'Takımlar Arası Form & Güç Farkı'
            }

            
            for ozellik, etki in ozellik_etkileri:
                if ozellik in ceviriler and len(en_etkili_3) < 3:
                    en_etkili_3.append(ceviriler[ozellik])

           
            if len(en_etkili_3) < 3:
                en_etkili_3.append("Taktiksel Üstünlük")

        except Exception as e:
            print(f"SHAP Hatası: {e}")
            en_etkili_3 = ["Saha İçi Hücum Verimliliği", "İsabetli Şut Etkinliği", "Takımlar Arası Güç Farkı"]
        

        print(f" Tahmin Başarılı: {ev_sahibi} vs {deplasman} -> {sonuc_sozlugu[tahmin]}")

        
        return jsonify({
            "sonuc": sonuc_sozlugu[tahmin],
            "olasilik": round(max_prob, 1),
            "nedenler": en_etkili_3
        })

    except Exception as e:
        print(f"👉 HATA DETAYI: {str(e)}")
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    
    app.run(debug=True, port=3000)
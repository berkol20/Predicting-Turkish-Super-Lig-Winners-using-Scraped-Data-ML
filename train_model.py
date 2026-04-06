import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

df = pd.read_csv("superlig_final_features.csv")


ozellikler = [
    'B365H', 'B365D', 'B365A', 
    'F_HG', 'F_AG', 'F_HST', 'F_AST', 
    'F_HPts', 'F_APts', 
    'Home_Attack_Eff', 'Away_Attack_Eff', 'Form_Diff'
]

X = df[ozellikler] 
y = df['FTR']      


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Model eğitiliyor, lütfen bekleyin...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


tahminler = model.predict(X_test)
basari_orani = accuracy_score(y_test, tahminler)

print("-" * 30)
print(f"Modelin Doğruluk Oranı (Accuracy): %{basari_orani * 100:.2f}")
print("-" * 30)
print("Detaylı Rapor:")
print(classification_report(y_test, tahminler))

joblib.dump(model, "superlig_tahmin_modeli.pkl")
print("Model 'superlig_tahmin_modeli.pkl' adıyla kaydedildi.")
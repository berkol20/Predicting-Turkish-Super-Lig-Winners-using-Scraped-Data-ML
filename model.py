import joblib

model = joblib.load("superlig_tahmin_modeli.pkl")

print("Model Tipi:", type(model))
print("Model Parametreleri:", model.get_params())

if hasattr(model, 'feature_importances_'):
    print("Özellik Önem Sıraları:", model.feature_importances_)
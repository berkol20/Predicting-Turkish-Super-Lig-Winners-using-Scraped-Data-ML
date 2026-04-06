Süper Lig Maç Sonucu Tahmin Sistemi (ML Tabanlı)
Bu proje, Türkiye Süper Lig verilerini kullanarak maç sonuçlarını tahmin eden uçtan uca bir makine öğrenmesi ve karar destek sistemi projesidir. Ankara Medipol Üniversitesi YBS Bölümü Bitirme Projesi kapsamında geliştirilmiştir.

🚀 Temel Özellikler

Veri Madenciliği: 2014-2024 yılları arasındaki 10 sezonluk maç verileri otomatik olarak çekilmiştir.

Özellik Mühendisliği: Takımların son 5 maçlık form durumları, hücum verimlilikleri ve güç farkları hesaplanarak modele dahil edilmiştir.

Makine Öğrenmesi: RandomForestClassifier algoritması ile yüksek doğruluklu tahminler üretilmektedir.

Açıklanabilir Yapay Zeka (XAI): SHAP entegrasyonu sayesinde modelin tahmin nedenleri (gol formu, şut etkinliği vb.) kullanıcıya sunulmaktadır.

Web Arayüzü: Flask backend ve Tailwind CSS frontend ile interaktif bir kullanıcı deneyimi sağlar.

🛠️ Teknolojiler

Dil: Python 3.x

Kütüphaneler: Pandas, Scikit-learn, Flask, SHAP, Joblib

Arayüz: HTML5, Tailwind CSS

📦 Kurulum

Depoyu klonlayın: git clone https://github.com/berkol20/Predicting-Turkish-Super-Lig-Winners-using-Scraped-Data-ML

Gereksinimleri yükleyin: pip install -r requirements.txt

Sunucuyu başlatın: python app.py

Tarayıcıda açın: http://127.0.0.1:3000

Turkish Super Lig Match Predictor (ML-Based)
An end-to-end Machine Learning and Decision Support System project that predicts football match outcomes using historical Turkish Super Lig data. Developed as a Senior Project for Ankara Medipol University, Management Information Systems (MIS) department.

🚀 Key Features

Data Mining: Automatically scraped 10 seasons of match data (2014-2024).

Feature Engineering: Calculated rolling form states (last 5 matches), attack efficiency, and relative strength differences.

Machine Learning: High-accuracy predictions using the RandomForestClassifier algorithm.

Explainable AI (XAI): Integrated SHAP to visualize the reasoning behind predictions (e.g., goal form, shot efficiency).

Web Interface: Interactive user experience powered by Flask (Backend) and Tailwind CSS (Frontend).

🛠️ Tech Stack

Language: Python 3.x

Libraries: Pandas, Scikit-learn, Flask, SHAP, Joblib

Frontend: HTML5, Tailwind CSS

📦 Installation

Clone the repo: git clone https://github.com/berkol20/Predicting-Turkish-Super-Lig-Winners-using-Scraped-Data-ML

Install dependencies: pip install -r requirements.txt

Run the application: python app.py

Access via browser: http://127.0.0.1:3000

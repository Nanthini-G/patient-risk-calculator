🩺 Patient Risk Calculator

A machine learning web app that predicts patient health risk score (1–5) based on age, lifestyle, and diagnosed diseases.

Features
- Predicts health risk score using XGBoost
- User-friendly Streamlit interface
- Preventive care suggestions
- Dataset with 5000 realistic patient records

Files
- `app.py` – Streamlit web application
- `xgboost_model.pkl` – Trained ML model
- `scaler.pkl` – Feature scaler
- `patient_risk_dataset.csv` – Original dataset
- `patient_risk_preprocessed.csv` – Preprocessed dataset

## ▶️ How to Run

pip install streamlit pandas numpy scikit-learn xgboost
streamlit run app.py

!pip install pandas numpy scikit-learn xgboost streamlit

!wget -q -O - ipv4.icanhazip.com
   tunnel password will be generated

! streamlit run app.py & npx localtunnel --port 8501
   port will open after entering password

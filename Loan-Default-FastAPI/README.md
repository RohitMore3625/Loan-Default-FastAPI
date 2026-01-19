# Loan Default Prediction API 🚀

An end-to-end Machine Learning project that predicts **loan default risk** using a real-world dataset and deploys the model using **FastAPI**.

---

## 📌 Project Overview

This project demonstrates:
- Data preprocessing & feature engineering
- Training a Random Forest classification model
- Saving ML artifacts (model, scaler, encoders)
- Deploying the model using FastAPI
- Testing via Swagger UI

The API predicts whether a loan applicant is likely to **default** and returns the **default probability**.

---

## 🛠️ Tech Stack

- Python 3.10
- Pandas
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib

---

## 📂 Project Structure
Loan-Default-FastAPI/
│
├── app/
│ ├── init.py
│ ├── main.py
│ ├── schemas.py
│ └── preprocess.py
│
├── data/
│ └── loan_approval_dataset.csv
│
├── model/
│ ├── loan_default_model.pkl
│ ├── scaler.pkl
│ └── encoders.pkl
│
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore


---

## ⚙️ How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/Loan-Default-FastAPI.git
cd Loan-Default-FastAPI

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Train the Model
python train_model.py


This generates:

loan_default_model.pkl

scaler.pkl

encoders.pkl

4️⃣ Start FastAPI Server
uvicorn app.main:app --reload

5️⃣ Test the API

Open your browser:

http://127.0.0.1:8000/docs

🔮 Sample API Request
{
  "education": "Graduate",
  "self_employed": "No",
  "income_annum": 500000,
  "loan_amount": 200000,
  "loan_term": 12,
  "cibil_score": 750,
  "residential_assets_value": 300000,
  "commercial_assets_value": 0,
  "luxury_assets_value": 0,
  "bank_asset_value": 100000
}

📊 Sample API Response
{
  "loan_default": 0,
  "default_probability": 0.077
}

📈 Business Impact

Helps banks identify high-risk loan applicants

Enables data-driven credit decisions

Reduces loan default losses

👤 Author

Rohit More
MBA – Business Analytics
Aspiring Data Analyst / Business Analyst


---

## ✅ STEP 3 — ADD README TO GIT & PUSH

Now run these commands:

```powershell
git add README.md
git commit -m "Add professional README documentation"
git push




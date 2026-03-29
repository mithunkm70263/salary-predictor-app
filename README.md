# 💰 Developer Salary Predictor

A Machine Learning web app that predicts a developer's annual salary based on experience, role, company details, and tech stack.

🔗 **Live App:** https://salary-predictor-app-4ubx9rdi5n6zrvguvsgaky.streamlit.app/  

---

## 🚀 Features

- Predicts annual developer salary in **USD**
- Takes inputs such as:
  - Years of experience
  - Education level
  - Developer role
  - Organization size
  - Country
  - Remote work type
  - Employment type
  - Industry
  - Technology stack (Languages, Frameworks, Tools, etc.)

---

## 🧠 Machine Learning Pipeline

### 1. Data Preprocessing
- Cleaned real-world survey dataset
- Handled missing values
- Filtered extreme salary values
- Converted experience into numerical format

### 2. Feature Engineering
- Transformed multi-value columns (e.g. `"Python;JavaScript"`) into binary features
- Selected top technologies to reduce dimensionality
- Applied **log transformation** to salary for better model performance

### 3. Encoding
- Used **OneHotEncoder** for categorical variables
- Maintained consistent feature structure using saved column order

### 4. Model Training
- Trained a **Random Forest Regressor**
- Evaluated using:
  - R² Score
  - MAE (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)

### 5. Deployment
- Saved model and preprocessing objects using **joblib**
- Built interactive UI using **Streamlit**
- Deployed on **Streamlit Cloud**

---

## 📊 Model Performance

- **Cross-Validation R²:** ~0.40+
- **Test R²:** ~0.40+
- **MAE:** ~10K–20K USD
- **RMSE:** ~20K–30K USD

> Note: Predictions are approximate and depend on input features.

---

## 🖥️ Tech Stack

- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **Seaborn, Matplotlib**
- **Streamlit**
- **Joblib**

---


---

## ⚠️ Disclaimer

This application provides an **estimated salary prediction** based on machine learning.  

- It does **not guarantee real-world salary outcomes**
- Predictions depend only on the provided inputs
- Real salaries vary due to factors like company, negotiation, and market conditions

---

## 💡 Key Learnings

- Feature engineering plays a bigger role than model complexity
- Real-world data is messy and requires careful preprocessing
- Deployment is a crucial step in making ML projects useful

---

## 🚀 Future Improvements

- Add more advanced models (e.g., XGBoost)
- Improve feature selection
- Add salary distribution visualizations
- Enhance UI/UX design

---

## 🙌 Acknowledgment

Dataset based on real-world developer survey data.

---

## 📬 Connect

If you found this project useful, feel free to connect or give feedback!


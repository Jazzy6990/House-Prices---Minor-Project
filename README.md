# 🏠 House Price Prediction Web App

A full-stack Flask web application that predicts house prices based on input features using a machine learning model.  
The app is trained on a regression dataset (e.g., Boston Housing / Kaggle House Prices) and provides real-time predictions via a simple web interface.

---

## 🚀 Features

✅ Interactive web form for inputting house attributes  
✅ Real-time price prediction using a trained ML model  
✅ Input validation and error handling  
✅ Cleaned and preprocessed dataset  
✅ Hyperparameter-tuned regression model  
✅ Simple, user-friendly interface  
✅ Portable — runs locally (no cloud needed)  

---

## 🎯 Purpose of the Project

House prices depend on multiple factors such as location, size, age, and neighborhood characteristics.  
Accurately predicting house prices is useful for:  

* Helping buyers and sellers make informed decisions  
* Assisting real estate companies with pricing strategies  
* Demonstrating practical applications of machine learning in economics  

---

## 📊 Dataset Info

* Example Source: [Boston Housing Dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#boston-house-prices-dataset) or [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)  
* Common Features include:  

  * CRIM: Per capita crime rate by town  
  * ZN: Proportion of residential land zoned for large lots  
  * RM: Average number of rooms per dwelling  
  * AGE: Proportion of owner-occupied units built prior to 1940  
  * TAX: Property tax rate  
  * LSTAT: % lower status of the population  
  * … and others depending on dataset  

* Target:  
  * *House Price (in $1000s)*  

---

## 🛠 Tech Stack

* Python 3.x  
* Flask  
* Scikit-learn  
* Pandas, NumPy  
* Matplotlib, Seaborn (for EDA)  
* HTML5, CSS3 (Jinja2 templates for frontend)  

---

## 📈 Model Details

* Model: Regression (Linear Regression / RandomForestRegressor )  
* Performed feature scaling & cleaning  
* Hyperparameter tuning with GridSearchCV  
* Achieved good accuracy (e.g., R² ~ 0.80 on test set)  
* Saved model: house_price_model.pkl  

---

## ⚙ Installation & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/house-price-prediction.git
   cd house-price-prediction

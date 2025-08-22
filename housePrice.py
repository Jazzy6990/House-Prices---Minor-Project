import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score , mean_absolute_error
import streamlit as st
import seaborn as sns

# Load Boston Housing dataset
data= pd.read_csv('C:/Users/acer/Documents/Aipython/minorProject/HousingData.csv')

# Selecting features and target variable
x= data[["CRIM", "ZN", "INDUS", "CHAS", "NOX",  "RM" , "AGE" , "DIS" , "RAD" ,  "TAX" ,  "PTRATIO",  "B" ,  "LSTAT"]]
y= data["MEDV"]

# Splitting the dataset into training and testing sets
# 80% for training and 20% for testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# handling missing values
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')

# Fit the imputer on the training data and transform both train and test sets
x_train = imputer.fit_transform(x_train)

# Training the model
model = LinearRegression()
model.fit(x_train, y_train)

# title for the Streamlit app
st.set_page_config(page_title="Boston Housing Price Predictor")
st.title("Boston Housing Price Predictor 🏠")

# Input sliders for features
CRIM = st.number_input("CRIM (per capita crime rate)", float(x.CRIM.min()), float(x.CRIM.max()), float(x.CRIM.mean()))
ZN = st.number_input("ZN (residential land %)", float(x.ZN.min()), float(x.ZN.max()), float(x.ZN.mean()))
INDUS = st.number_input("INDUS (non-retail business acres %)", float(x.INDUS.min()), float(x.INDUS.max()), float(x.INDUS.mean()))
CHAS = st.selectbox("CHAS (next to Charles River? 0=No, 1=Yes)", [0,1])
NOX = st.number_input("NOx (nitric oxides concentration)", float(x.NOX.min()), float(x.NOX.max()), float(x.NOX.mean()))
RM = st.number_input("RM (avg rooms per dwelling)", float(x.RM.min()), float(x.RM.max()), float(x.RM.mean()))
AGE = st.number_input("AGE (built before 1940 %)", float(x.AGE.min()), float(x.AGE.max()), float(x.AGE.mean()))
DIS = st.number_input("DIS (distance to employment centers)", float(x.DIS.min()), float(x.DIS.max()), float(x.DIS.mean()))
RAD = st.number_input("RAD (accessibility to highways)", float(x.RAD.min()), float(x.RAD.max()), float(x.RAD.mean()))
TAX = st.number_input("TAx (property tax rate)", float(x.TAX.min()), float(x.TAX.max()), float(x.TAX.mean()))
PTRATIO = st.number_input("PTRATIO (pupil-teacher ratio)", float(x.PTRATIO.min()), float(x.PTRATIO.max()), float(x.PTRATIO.mean()))
B = st.number_input("B (proportion of black residents)", float(x.B.min()), float(x.B.max()), float(x.B.mean()))
LSTAT = st.number_input("LSTAT (lower status population %)", float(x.LSTAT.min()), float(x.LSTAT.max()), float(x.LSTAT.mean()))

# Predicting the price
if st.button("Predict Price"):
    x_test = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT]])
    x_test = imputer.transform(x_test)  # Apply the same imputation
    y_pred = model.predict(x_test)  # Predicting the price
    st.success(f"The predicted median house price is ${y_pred[0] * 1000:,.2f}")  # Displaying the result in dollars with 2 decimal places

# Visualizing the data
st.subheader("RM vs MEDV")
fig, ax = plt.subplots()
sns.scatterplot(x=data['RM'], y=data['MEDV'], ax=ax)
ax.set_xlabel("Average Rooms (RM)")
ax.set_ylabel("Median Price (MEDV)")
st.pyplot(fig)


# Uncomment the following lines to run the model and evaluate it


# x_test = imputer.transform(x_test)
# y_pred = model.predict(x_test)

# print("Coefficients:", model.coef_)
# print("Intercept:", model.intercept_)

# print("5 predictions", y_pred[:5])

# mse=mean_squared_error(y_test, y_pred)
# print("Mean Squared Error:", mse)

# rmse = np.sqrt(mse)
# print("Root Mean Squared Error:", rmse)

# mae = mean_absolute_error(y_test, y_pred)
# print("Mean Absolute Error:", mae)

# r2 = r2_score(y_test, y_pred)
# print("R^2 Score:", r2)

# plt.scatter(y_test, y_pred)
# plt.xlabel("Actual Prices")
# plt.ylabel("Predicted Prices")
# plt.title("Actual vs Predicted House Prices")
# plt.show()


# residuals = y_test - y_pred
# plt.hist(residuals, bins=30)
# plt.xlabel("Residuals")
# plt.ylabel("Frequency")
# plt.title("Distribution of Residuals")
# plt.show()
# Importing the libraries
import yfinance as yp
import pandas as pd
import matplotlib.pyplot as mat
import seaborn as sb
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error , r2_score



# Downloading the stockdata
ticker = "AAPL"
data = yp.download(ticker, start="2015-01-01", end="2023-12-31")

print("Data-Sheet", data.shape)
print(data.head())

#Feature engineering
data["MA5"]    = data["Close"].rolling(window=5).mean()
data["MA10"]   = data["Close"].rolling(window=10).mean()
data["Return"] = data["Close"].pct_change()

#target variable: Next day close price
data["Target"] = data["Close"].shift(-1)

# Drop the missing data from rolling
data = data.dropna()

# Define features and Target
x = data[["Close" , "Volume" , "MA5" , "MA10" , "Return"]]
y = data["Target"]

# Train_test slpit
x_train, x_test, y_train, y_test = train_test_split(x , y, test_size=0.2, shuffle=False)

#Feature Scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Train models
# linear regression
lr = LinearRegression()
lr.fit(x_train_scaled, y_train)
y_pred_lr = lr.predict(x_test_scaled)

# Random forest regressor
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(x_test_scaled, y_train)
y_pred_rf = rf.predict(x_test_scaled)

# Model evaluation
print("\n Linear Regression Performance:")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("R2 score:", r2_score(y_test, y_pred_rf))

print("\n Random Forest Performance:")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("R2 score:", r2_score(y_test, y_pred_rf))

# Plotting actual vs predicted
mat.figure(figsize=(12,6))
mat.plot(y_test.values, label="Actual Price", color="blue")
mat.plot(y_pred_rf, label="Predicted Price(RF)", color="red")
mat.title(f"{ticker} Stock Price Predictor")
mat.xlabel("Days")
mat.ylabel("Price")
mat.legend()
mat.show

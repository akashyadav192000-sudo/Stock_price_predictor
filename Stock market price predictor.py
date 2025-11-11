import streamlit as st
import yfinance as yp
import pandas as pd
import matplotlib.pyplot as mat
import numpy as np
import datetime as dt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error , r2_score




# Date widget in the first column

logo1 = "170974_stocks_icon.png"

with st.sidebar:
    with st.container(horizontal=True, width="stretch"):
     st.image("box_icon.png" , width=40)
     st.write("Stock Price Prediction")
    with st.container(border=True):
        ticker = st.text_input("eg.AAPL")
    with st.container(border=True):
        start_date = st.date_input("Select Start_Date", format="YYYY/MM/DD", width="stretch" )
    with st.container(border=True):
        end_date   = st.date_input("Select End_Date", format="YYYY/MM/DD", width="stretch")

# defining the fucntion to load data

def load_data(a):
    df = yp.download(a, start=start_date, end=end_date)
    df["MA5"]    = df["Close"].rolling(window=5).mean()
    df["MA10"]   = df["Close"].rolling(window=10).mean()
    df["Return"] = df["Close"].pct_change()
    df["Target"] = df["Close"].shift(-1)
    df.dropna()
    return df

#Creating the heading logo

with st.container(border=False, horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
     st.image("170974_stocks_icon.png", width=40)
     st.header("Stock Prediction Tool")

# Running the data
with st.container(border=True):
    if ticker:
        df = load_data(ticker)
        st.subheader(f"Stock Price of {ticker}")
        st.line_chart(df['Close'])
        st.dataframe(df)

features = ["Close" , "Volume" , "MA5" , "MA10", "Return"]
x = df[features]
y = df["Target"]

# Splitting the data into test and train
x_train , x_test , y_train , y_test = train_test_split( x, y, test_size=0.2, shuffle=False)
scale = StandardScaler()
x_test_scale  = scale.fit_transform(x_test)
x_train_scale = scale.fit_transform(x_train)

with st.container(horizontal_alignment="center"):
    st.dataframe(x_test_scale)
    st.dataframe(x_train_scale)

# Making the model
model = RandomForestRegressor(n_estimators=100 , random_state=42)
model.fit(x_train_scale, y_train)
y_pred = model.predict(x_test_scale)

# Metrics of RMSE and R2
rmse = np.sqrt(mean_squared_error(y_test[:-1], y_pred[:-1]))
r2 = r2_score(y_test[:-1], y_pred[:-1])

#Displaying model performance
st.markdown("Model Perfomance")
st.info(f"RMSE Score:{rmse}")
st.info(f"R2 Score:{r2}")

# plotting the data
st.line_chart(y_pred)
st.line_chart(y_test)


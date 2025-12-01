import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, r2_score

# -------------------------------------------------------
#                     LOAD DATA
# -------------------------------------------------------
data = pd.read_csv('C:/Users/sanee/OneDrive/Desktop/mini ml project/mileage.csv')
df = pd.DataFrame(data)


df = df.drop(columns= ['model','price'] ,axis=1)

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == object:
        df[col] = le.fit_transform(df[col])

X = df.drop(columns=['mpg'])
y = df['mpg']   

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

mape = mean_absolute_percentage_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# -------------------------------------------------------
#              Streamlit Section
# -------------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-image: url("https://images.unsplash.com/photo-1503376780353-7e6692767b70?q=80&w=1920");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.stSelectbox > div > div > svg {
    fill: white !important;
}

/* SOLID FORM CONTAINER (NO BLUR, NO FLICKER) */
div.form-container {
    background: rgba(0, 0, 0, 0.90);
    padding: 30px;
    border-radius: 15px;
    width: 60%;
    margin: 30px auto;
    color: white;
    box-shadow: 0px 5px 25px rgba(0,0,0,0.5);
}

</style>
""", unsafe_allow_html=True)



# =======================
# ------------Title--------------------
# =======================
st.markdown("""
<div class="title-box">
    <h1 style='color:#00aaff;text-align: center;'>Car Mileage Predictor</h1>
    <h3 style='color:#b3e7ff;text-align : center;'>Powered by Linear Regression</h3>
</div>
""", unsafe_allow_html=True)

def input_features(df):
    st.subheader("Enter Car Details")

    transmission = st.selectbox("Transmission", ['Manual', 'Automatic'])
    fuelType = st.selectbox("Fuel Type", ['Petrol', 'Diesel'])
    make = st.selectbox("Make", ['Audi', 'BMW', 'Volkswagon', 'Ford', 'Hundayi', 'Toyota'])

    year = st.number_input("Year", min_value=1990, max_value=2025, value=int(df["year"].median()))
    mileage = st.number_input("Mileage", min_value=0, value=int(df["mileage"].median()))
    tax = st.number_input("Tax", min_value=0, value=int(df["tax"].median()))
    engineSize = st.number_input("Engine Size", min_value=0.0, value=float(df["engineSize"].median()), step=0.1)

    # manual encoders
    transmission_map = {"Manual": 1, "Automatic": 0}
    fuel_map = {"Petrol": 1, "Diesel": 0}
    make_map = {"Audi": 0, "BMW": 1, "Volkswagon": 2, "Ford": 3, "Hundayi": 4, "Toyota": 5}

    input_df = pd.DataFrame({
        "year": [year],
        "transmission": [transmission_map[transmission]],
        "mileage": [mileage],
        "fuelType": [fuel_map[fuelType]],
        "tax": [tax],
        "engineSize": [engineSize],
        "Make": [make_map[make]],   
    })

    return input_df

input_df = input_features(df)

# -------------------- Encode objects --------------------
for i in input_df.columns:
    if df[i].dtype == object:
        input_df[i] = le.fit_transform(input_df[i])

input_scaled = sc.transform(input_df)

prediction = lr.predict(input_scaled)[0]

# --------------------  Result   --------------------
if st.button("Predict Mileage"):
    st.success(f"Predicted Mileage: {round(prediction, 2)} MPG")


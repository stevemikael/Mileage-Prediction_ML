import streamlit as st
import pandas
import numpy 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression

data = pandas.read_csv('C:/Users/sanee/OneDrive/Desktop/mini ml project/mileage.csv')
df = pandas.DataFrame(data)
df.isna().sum()
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for i in df:
    if df[i].dtype == object:

        df[i] = le.fit_transform(df[i])

X = df.drop(columns=['mpg'])
y = df.iloc[:,-2]

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3)

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X_train = sc.fit_transform(X_train)

X_test  = sc.fit_transform(X_test)

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

model = lr.fit(X_train,y_train)

y_pred = model.predict(X_test)

# print(model.coef_)
#print(model.intercept_)

from sklearn.metrics import mean_absolute_percentage_error

mape = mean_absolute_percentage_error(y_pred,y_test)

#print(mape)

from sklearn.metrics import r2_score

score = r2_score(y_pred,y_test)

#print(score)

# -------------------------------- Streamlit Section------------------------------------------------
import streamlit as st

# =======================
# GLOBAL CSS
# =======================
st.markdown("""
<style>

.stApp {
    background-image: url("https://images.unsplash.com/photo-1503376780353-7e6692767b70?q=80&w=1920");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* TITLE BOX */
.title-box {
    background: rgba(0, 0, 0, 0.45);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    backdrop-filter: blur(10px);
    width: 60%;
    margin: 40px auto;
}

/* REAL FORM CONTAINER (STREAMLIT BLOCK) */
div.form-container {
    background: rgba(0, 0, 0, 0.85);
    padding: 30px;
    border-radius: 15px;
    width: 60%;
    margin: 30px auto;
    color: white;
    box-shadow: 0px 5px 25px rgba(0,0,0,0.5);
}

/* Style input fields */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div {
    background: rgba(255,255,255,0.15) !important;
    color: white !important;
}

.stSelectbox > div > div > svg {
    fill: white !important;
}

</style>
""", unsafe_allow_html=True)


# =======================
# TITLE
# =======================
st.markdown("""
<div class="title-box">
    <h1 style='color:#00aaff;'>Car Mileage Predictor</h1>
</div>
""", unsafe_allow_html=True)


# =======================
# FORM BOX (REAL FIX)
# =======================
form_box = st.container()

# Add CSS class to this container
form_box.markdown("<div class='form-container'>", unsafe_allow_html=True)

with form_box.form("car_form"):
    st.subheader("Enter Car Details")

    make = st.selectbox("Car Make", ["Audi", "BMW", "Mercedes"])
    model = st.text_input("Model")
    price = st.number_input("Price")
    year = st.number_input("Year", min_value=1990, max_value=2024)
    km = st.number_input("Kilometers Driven")
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

    submit = st.form_submit_button("Predict Mileage")
    if submit:
        st.success("Prediction Completed!")

# Close wrapper
form_box.markdown("</div>", unsafe_allow_html=True)

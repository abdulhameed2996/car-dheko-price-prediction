import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Dheko Price Predictor", page_icon="🚗")


@st.cache_resource
def load_model():
    return joblib.load("models/car_price_model.pkl")


@st.cache_data
def load_cars():
    return pd.read_csv("data/cleaned/cars_clean.csv")


model = load_model()
cars = load_cars()

st.title("🚗 Used Car Price Predictor")
st.write("Choose the car's details to get an estimated price.")

left, right = st.columns(2)

with left:
    brand = st.selectbox("Brand", sorted(cars["brand"].unique()))
    brand_cars = cars[cars["brand"] == brand]
    car_model = st.selectbox("Model", sorted(brand_cars["model"].unique()))
    model_cars = brand_cars[brand_cars["model"] == car_model]
    fuel = st.selectbox("Fuel type", sorted(model_cars["fuel_type"].unique()))
    fuel_cars = model_cars[model_cars["fuel_type"] == fuel]
    gearbox = st.selectbox("Transmission", sorted(fuel_cars["transmission"].unique()))
    same_cars = fuel_cars[fuel_cars["transmission"] == gearbox]

with right:
    year = st.number_input("Model year", 2000, 2023, 2018)
    km = st.number_input("Km driven", 100, 300000, 50000, step=1000)
    owners = st.selectbox("Number of owners", [1, 2, 3, 4, 5])
    insurance = st.selectbox("Insurance", sorted(cars["insurance"].unique()))
    city = st.selectbox("City", sorted(cars["city"].unique()))

if st.button("Predict price", type="primary"):
    # Build one row with the same columns the model was trained on
    car = pd.DataFrame([{
        "brand": brand,
        "model": car_model,
        "model_year": year,
        "km_driven": km,
        "fuel_type": fuel,
        "body_type": same_cars["body_type"].mode()[0],
        "transmission": gearbox,
        "owners": owners,
        "insurance": insurance,
        "mileage": same_cars["mileage"].median(),
        "engine_cc": same_cars["engine_cc"].median(),
        "power_bhp": same_cars["power_bhp"].median(),
        "torque_nm": same_cars["torque_nm"].median(),
        "seats": same_cars["seats"].median(),
        "feature_count": same_cars["feature_count"].median(),
        "city": city,
    }])
    price = model.predict(car)[0]

    if price < 50000:
        st.warning("Sorry, there isn't enough data to price this car reliably.")
    else:
        st.success(f"Estimated price: ₹ {price / 100000:.2f} lakh")
        if price < 1000000:
            st.write("In testing, cars under ₹10 lakh were off by about ₹0.51 lakh on average.")
        else:
            st.write("In testing, cars of ₹10 lakh and above were off by about ₹3.24 lakh on average.")

    if len(same_cars) < 10:
        st.info(f"Similar cars in our data: only {len(same_cars)}. Treat this as a rough guess.")
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# 1. Configure Page Layout
st.set_page_config(
    page_title='California Housing Price Predictor', page_icon='🏡', layout='centered'
)




# 2. Cached Resource Loader for Fast Performance
@st.cache_resource
def load_artifact():
  return joblib.load('housing_model_artifact.pkl')




# Load our saved dictionary
artifact = load_artifact()
model = artifact['model']
scaler = artifact['scaler']


# 3. User Interface Design
st.title('🏡 California Housing Price Predictor')
st.markdown(
    'Enter the median income details below to estimate the median house value'
    ' using our trained Linear Regression model.'
)


# Sidebar / Main input control
st.subheader('Input Parameters')
median_income = st.slider(
    'Median Income (in $10k blocks)',
    min_value=0.5,
    max_value=15.0,
    value=3.5,
    step=0.1,
)


# 4. Prediction Logic
if st.button('Predict House Value', type='primary'):
  # Prepare input data in correct 2D shape matching training features
  input_data = pd.DataFrame([[median_income]], columns=['median_income'])


  # Scale input using our saved scaler
  input_scaled = scaler.transform(input_data)


  # Generate prediction
  prediction = model.predict(input_scaled)[0]


  # Display Result cleanly
  st.success(
      f'Estimated Median House Value: **${prediction:,.2f}**'
  )




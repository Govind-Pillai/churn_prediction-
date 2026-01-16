import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# Function to load model and preprocessors
@st.cache_resource
def load_resources():
    # Load the trained model
    model = tf.keras.models.load_model('churn_model.keras')
    
    # Load data to partialy fit preprocessors
    # We need to recreate the exact same transformations
    df = pd.read_csv("./data/Churn_Modelling.csv")
    X = df.iloc[:, 3:-1].values
    y = df.iloc[:, -1].values
    
    # Label Encoding for Gender
    le = LabelEncoder()
    # Fit on the column as in notebook - column index 2 is Gender
    X[:, 2] = le.fit_transform(X[:, 2])
    
    # OneHotEncoding for Geography
    # Column index 1 is Geography
    ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
    X = np.array(ct.fit_transform(X))
    
    # Feature Scaling
    # We need to split to get the same scaler fit as in training
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    # The scaler is now fitted on X_train
    
    return model, le, ct, sc

# Main app
def main():
    st.title("Customer Churn Prediction")
    st.markdown("Enter customer details to predict the probability of churn.")

    # Load resources
    try:
        model, le, ct, sc = load_resources()
    except Exception as e:
        st.error(f"Error loading model or data: {e}")
        return

    # User Inputs
    st.subheader("Customer Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        tenure = st.slider("Tenure (Years)", 0, 10, 3)

    with col2:
        balance = st.number_input("Balance", min_value=0.0, value=60000.0)
        num_of_products = st.slider("Number of Products", 1, 4, 2)
        has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        is_active_member = st.selectbox("Is Active Member?", ["Yes", "No"])
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

    # Prepare Input for Prediction
    if st.button("Predict"):
        # Convert categorical inputs
        has_cr_card_val = 1 if has_cr_card == "Yes" else 0
        is_active_member_val = 1 if is_active_member == "Yes" else 0
        
        # Create input array strictly matching the structure expected by the preprocessors
        # Original X columns: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Geography': [geography],
            'Gender': [gender],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_of_products],
            'HasCrCard': [has_cr_card_val],
            'IsActiveMember': [is_active_member_val],
            'EstimatedSalary': [estimated_salary]
        })
        
        # We need raw numpy array to match the notebook's X structure
        # X = df.iloc[:, 3:-1].values 
        # Columns 3:-1 in CSV were: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
        input_values = input_data.values
        
        # Apply Preprocessing
        try:
            # 1. Label Encode Gender (Column index 2)
            input_values[:, 2] = le.transform(input_values[:, 2])
            
            # 2. OneHot Encode Geography (Column index 1)
            # transform expects the full array structure it was trained on
            input_values = np.array(ct.transform(input_values))
            
            # 3. Scale
            input_values = sc.transform(input_values)
            
            # Predict
            prediction = model.predict(input_values)
            probability = prediction[0][0]
            
            # Display Result
            st.divider()
            st.subheader("Prediction Result")
            
            if probability > 0.5:
                st.error(f"**Churn Predicted** (Probability: {probability:.2%})")
                st.write("The customer is likely to leave the bank.")
            else:
                st.success(f"**No Churn Predicted** (Probability: {probability:.2%})")
                st.write("The customer is likely to stay with the bank.")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()

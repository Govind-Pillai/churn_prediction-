# Customer Churn Prediction App

This project demonstrates a Deep Learning model to predict customer churn in a bank. It includes a training notebook and a Streamlit web application for interactive predictions.

## Project Structure

- `deeplearning.ipynb`: Jupyter notebook containing the data analysis, preprocessing, model training (ANN), and evaluation.
- `churn_model.keras`: The saved Keras model trained in the notebook.
- `app.py`: The Streamlit application that loads the model and provides a user interface for predictions.
- `data/Churn_Modelling.csv`: The dataset used for training and ensuring consistent preprocessing in the app.

## Setup & Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install dependencies**:
    Make sure you have Python installed. You can install the required libraries using pip:
    ```bash
    pip install streamlit pandas numpy tensorflow scikit-learn
    ```

## Running the Application

To start the Streamlit app, run the following command in your terminal:

```bash
streamlit run app.py
```

The app will open in your default web browser (usually at `http://localhost:8501`).

## Usage

1.  **Enter Customer Details**: Use the sidebar/main form to input customer information such as Credit Score, Geography, Gender, Age, Tenure, Balance, etc.
2.  **Predict**: Click the "Predict" button.
3.  **View Result**: The app will display whether the customer is likely to churn ("Churn Predicted") or stay ("No Churn Predicted") along with the probability score.

## Model Details

- **Architecture**: Artificial Neural Network (ANN) with dense layers and dropout for regularization.
- **Input Features**: 10 features including demographics and financial information.
- **Preprocessing**: Label Encoding for Gender, One-Hot Encoding for Geography, and Standard Scaling for numerical features.

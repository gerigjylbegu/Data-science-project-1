# Home Credit Default Risk Prediction

This project predicts the probability of default for loan applicants using the Home Credit dataset. It features a full workflow: proof of concept, data exploration, model training and testing, and a Streamlit web application for batch predictions.

The project is built upon a Kaggle competition. For information about the competition or the data source, please visit [https://www.kaggle.com/c/home-credit-default-risk](https://www.kaggle.com/c/home-credit-default-risk).

## How to Read & Understand the Project

- **[Proof-of-Concept.md](Proof-of-Concept.md):** Start here for an overview of the business problem, solution, and approach.
- **Notebooks:**
  - `home_credit_EDA.ipynb`: Exploratory Data Analysis—understand the data and key features. Transformations of raw data files.
  - `home_credit_model.ipynb`: Model training and evaluation of the selected models. Predictions.
- **functions.py:** Helper functions used in the notebooks.
- **app/app.py:** Streamlit web application for batch predictions.
- **app/XGBoost_model.pkl:** Trained XGBoost model serialized for deployment.
- **home-credit-default-risk/**: Raw data files.

## How to Run

### 1. Web Application
Access the deployed Streamlit app:  
[https://loan-image-570295047264.europe-west1.run.app](https://loan-image-570295047264.europe-west1.run.app)

- Upload a CSV file (up to 200 MB) with applicant data.
- The app processes the file, makes predictions, and returns a downloadable results file.

### 2. Local Setup with Docker

- Build and run the app locally:
  ```sh
  docker build -t home-credit-app .
  docker run -p 8501:8501 home-credit-app
  ```

## Conclusion

The XGBoost model provides accurate predictions for loan default risk. The web app enables fast, large-scale predictions via CSV upload, making it practical for business use.

For more details, see the notebooks and [Proof-of-Concept.md](Proof-of-Concept.md)
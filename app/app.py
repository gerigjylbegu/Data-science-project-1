import streamlit as st
import pandas as pd
import pickle
import os
from typing import Tuple

model = pickle.load(open("XGBoost_model.pkl", "rb"))


def preprocess_input(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preprocess input data by making sure that categorical columns are of "category" type and extracting the ID column.
    The model does not use the SK_ID_CURR column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing loan applicant data.

    Returns
    -------
    df : pd.DataFrame
        Preprocessed DataFrame with categorical columns encoded and the ID column removed.
    ID : pd.Series
        Series containing the loan applicant IDs.
    """
    cat_cols = df.select_dtypes(include=["object"]).columns
    df[cat_cols] = df[cat_cols].astype("category")
    ID = df["SK_ID_CURR"]
    df = df.drop("SK_ID_CURR", axis=1)
    return df, ID # type: ignore


st.title("Loan Default Prediction")

st.write(
    "Upload a CSV file with loan applicant data (previewing only the first 10 instances)."
)

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file:
    df_input = pd.read_csv(uploaded_file)

    st.write("Input Data Preview:", df_input.head(10))

    if len(df_input) == 0:
        st.error("The uploaded file is empty.")
        st.stop()

    df_processed, ID = preprocess_input(df_input)

    probs = model.predict_proba(df_processed)[:, 1]
    results_df = pd.DataFrame({"SK_ID_CURR": ID, "TARGET": probs}).set_index(
        "SK_ID_CURR"
    )

    st.write("Prediction Results:")
    st.dataframe(results_df)

    csv = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Results as CSV",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv",
    )

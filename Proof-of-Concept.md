
**Project Title:** Home Credit Default Risk Prediction

**Objectives:** 
- Develop a machine learning model to predict the likelihood of default for home credit applications.
- Reach the best possible metric score for the model within the scope of the project.
- Deploy the model on Google Cloud Platform.

**Scope**: 
- The project will make use the available datasets without any excessive feature engineering or domain knowledge.
- The main metric for the evaluation of the model will be ROC AUC score, which is a threshold independent metric that measures a model's ability to distinguish between positive and negative classes. This is important because the objective is not to predict the class per se, but to predict the probability of class 1.

**Dataset:** The datasets used for this project are a series of csv files from the Home Credit Default Risk kaggle competition, which contain information about credit applications, including applicant demographics, credit history, and loan details. The main dataset to be used for training is "application_train.csv".

**Methodology:**

1. **Data Preprocessing:** The dataset will be preprocessed to handle missing values, encode categorical variables, and scale numerical features.
2. **Feature Engineering:** Additional features will be extracted from the other datasets to improve model performance, without tapping into domain knowledge.
3. **Model Selection:** Four machine learning algorithms will be used for this project: XGBoost, XGBoost without prior encoding, LightGBM (native categorical feature handling), and Histogram Gradient Boosting, Ensemble of the best models.
4. **Hyperparameter Tuning:** Hyperparameters for each model will be tuned using the Optuna library to optimize performance.
5. **Model Evaluation:** The performance of each model will be evaluated using metrics such as accuracy, F1-score, precision, recall, and ROC-AUC score.
6. **Model Deployment**: The best model will be deployed via a streamlit application on GoogleCLoudPlatform.

**Expected Outcomes:**
- The best performing models out of the four are expected to be the XGBoost with prior encoding and LightGBM models.
- The ROC AUC score is expected to come close to 0.7 for the best performing model (given that the highest on the leadboard is only around 0.8)
- The model will be accessible through a streamlit application where a csv file containing client data in the same format that used for training (essentially what was provided by the competition) can be uploaded and the model will predict the probability of default for each client and make the results downloadable as a csv file.
- The streamlit application will be deployed on Google Cloud Platform.

**Success Criterea**:
- The project will reach the best possible ROC AUC score for the model within the scope of the project, that is close to or higher than that which is expected.
- The deployment of the model will be successful and the streamlit application will be accessible via a link.

**Conclusion:**

This project provides a machine learning solution for predicting loan default risk. By achieving satisfactory predictive performance and deploying the model through an easy-to-use Streamlit app on Google Cloud, it demonstrates practical impact and scalability.

**Future Work:**

* Collect more data to improve model performance and generalizability.
* Experiment with other machine learning algorithms and techniques.
* Investigate the use of additional features, such as domain knowledge features, to improve model performance.
# **Project Title:** Home Credit Default Risk Prediction

### **Objectives:** 
- Develop a machine learning model to predict the likelihood of default for home credit applications.
- Reach the best possible metric score for the model within the scope of the project.
- Deploy the model on Google Cloud Platform.

### **Scope**: 
- The project will make use the available datasets without any excessive feature engineering or domain knowledge.
- The main metric for the evaluation of the model will be ROC AUC score (Receiver Operating Characteristic Area Under the Curve), which is a threshold independent performance metric that measures a model's ability to distinguish between positive and negative classes. This is important because the objective is not to predict the class per se, but to predict the probability of class 1 (individuals who defaulted on the loan).

### **Dataset:** The datasets used for this project are a series of csv files from the Home Credit Default Risk kaggle competition, which contain information about credit applications, including applicant demographics, credit history, and loan details. The main dataset to be used for training is "application_train.csv".

### **Methodology:**

1. **Data Preprocessing:** The dataset will be preprocessed to handle missing values, encode categorical variables, and scale numerical features.
2. **Feature Engineering:** Additional features will be extracted from the other datasets to improve model performance, without tapping into domain knowledge.
3. **Model Selection:** Four machine learning algorithms will be used for this project: XGBoost, XGBoost without prior encoding, LightGBM (native categorical feature handling), and Histogram Gradient Boosting, Ensemble of the best models.
4. **Hyperparameter Tuning:** Hyperparameters for each model will be tuned using the Optuna library to optimize performance.
5. **Model Evaluation:** The performance of each model will be evaluated using metrics such as accuracy, F1-score, precision, recall, and ROC-AUC score.
6. **Model Deployment**: The best model will be deployed via a streamlit application on GoogleCLoudPlatform.

# **Outcome in a nutshell**:

The project is divided into three different parts each addressing a different aspect of the problem:

1. *Exploratory data analysis and some feature engineering*: This part is done in the `home_credit_EDA.ipynb` notebook. Here I go in depth on the main dataset and extract some features from the bureau dataset which become part of the final train and test datasets.

2. *Model selection, training and tuning*: Having already created a somewhat polished version of the datasets, I move on to training different models on this data and then tuning them to give the best performance within the pre-detrmined scope. Afterwards, I selected the best performing model and serialized it (saved the trained and tuned version of it in a pickle-type file) for later use.

3. *Deployment*: This part is mostly done within the `/app` folder. Here I created a streamlit application which takes a csv file with client data as input and uses the pre-trained model to give a file which contains the client ID next to their probability of default. The results file is downloadable as well, so that it can be saved for later use.

Now that I've explained the general outline of the project, I will go into further detail on each of the parts, focusing on what was the most important part of each one.

## Part 1: Exploratory Data Analysis and Feature Engineering

As previously mentioned, this part is done in the `home_credit_EDA.ipynb` notebook. Here I go in depth on the main dataset (`application_train.csv`) and extract some features from the bureau dataset which become part of the final train and test datasets.

### General information
The main dataset has 122 features in total adn 307511 entries (clients) with three different data types: discrete numerical (int), continuous numerical (float), categorical (object) as seen in the figure below:

<p align="center"><img src="images/image-1.png" alt="dtypes" width="500" style="height:auto;"></p>

There were a lot of missing data in each column. In fact 67 of the columns had missing data anywhere between 0.0003% to about 70% :

<p align="center"><img src="images/image-2.png" alt="missing data" width="400" style="height:auto;"></p>

Despite all this, not all was bad with the dataset, as fortunately there were no duplicates in it. This is important because it means that no two clients were the same, and as a result the data is diverse enough for us (and the model) to be able to generalize well.

However, for good generalization we do not want the data to be too diverse. That is to say we want to avoid having values that are so far from the rest and that can thwart the model's focus from the most representative pattern that the data can describe. These values are called anomalies. To give you an example of what I mean by this let's take a look at the cumulative distribution of the DAYS_EMPLOYED column:

<p align="center"><img src="images/image-3.png" alt="ecdf" width="400" style="height:auto;"></p>

Around 82% of the data sits in a close range of -18000 days to 0, while the remaining 18% is set to be 365243 days. This column shows how many days a client has been emplyed up until the day they applied for the loan and is expressed in negative values. The huge positive value of 365243 means that the client WILL be employed for an extra 1000 years after the application. This clearly is an anomaly and would confuse the model. I believe this value was put there as a stand-in for missing information, hence I replaced it with nothing (NaN) to avoid confusing the model.

- **NOTE**: From this point on, in order to ensure data leakage and wrongfully representing the findings of my analysis, I split the main dataset into two parts: train (70%) and test (30%). The test set will be used later on to evaluate the performance of the models as it will serve as previously unseen data.

Actually, the proportion and number of anomalies was not really high in the dataset. Using an Isolation forest I checked for the presence of anomalies (in the train set) and found very few:

<p align="center"><img src="images/image-4.png" alt="anomalies" width="200" style="height:auto;"></p>

### EDA part
To ease the understanding of my analysis I intended to split the features into groups based on two things: the prefix of the column names, and what the column represents.

There are 36 different prefixes, but based on what these groups represent they could be clustered up into less groups. I would like to present the most meaningful/significant ones:

1. AMT_ group: This group describes amount related features. It has 10 features in total but the most meaningful ones are:
    - AMT ANNUITY: the amount to be paid monthly to repay the loan
    - AMT CREDIT: the total amount loaned
    - AMT GOODS PRICE: the price of the goods for which the loan is given (for consumer loans)

<p align="center"><img src="images/image-5.png" alt="amt" ></p>
<p align="center"><img src="images/image-6.png" alt="amt" ></p>
<p align="center"><img src="images/image-7.png" alt="amt" ></p>

These features are not normally distributed, and statistically speaking they are all significant to the target value (in other words there is a relationship between them and any difference observed in the target with respect to these features is likely not random).


<p align="center"><img src="images/image-8.png" alt="Corr AMT"></p>


Unfortunately, this relationship is not linear, otherwize the Pearson correlation score would have been able to show us that. Such relationships call for a non-linear model.

2. CODE_GENDER: This group contains only one feature, the gender of the client. This feature is categorical and there was only one wrong entry which was corrected manually to be included into the "Male" category, and there are otherwize no missing data.

<p align="center"><img src="images/image-9.png" alt="dist gender"></p>

From the figure above, I can see that there is an imbalance among the people who repaid their loan in full (group 0). However, there is not too much of a difference between males and females who had issues paying their loan (group 1). We have to keep in mind, though, that in such a big dataset even a 1.1% difference is significant.

3. DAYS_ Group: This group describes how many days have passed from the date of a certain event until the day of the loan application. The most meaningful features are:
    - DAYS_BIRTH: the number of days from birth until the day of the loan application.
    - DAYS_EMPLOYED: the number of days the client has been employed for until the day of the loan application.

<p align="center"><img src="images/image-10.png" alt="days birth"></p>
<p align="center"><img src="images/image-11.png" alt="days employed"></p>

The distributions of these features are not normal, and their relationship with the target is not linear, however, they are really significant. In my opinion, both age and duration of employment are important factors in determinig loan repayment. Of course multiple factors come into play, but I believe, in general, that older people with stable jobs are less likely to default on their loans.

<p align="center"><img src="images/image-12.png" alt="corr days" width="800" style="height:auto;"></p>

4. OWN_CAR_AGE: This group contains only one feature, the age of the client's car. This feature is continuous numerical and the only missing data are from people who do not possess a car.

<p align="center"><img src="images/image-13.png" alt="car age"></p>

 The distribution is not normal, and the relationship with the target is not linear, but the assumption made here is that the older the car the higher the probability of default. 

 In my opinion, cars are an expensive good and those with younger cars are more likely to have bought it in recent years. If they took a loan for it, the bank has data and a full picture of how they managed the car loan, making it easier to trust this client if there were/are no issues flagged in the system. Additionally, if they had purchased without taking a loan, that means that they are more likely to have the financial means to pay back this loan.

5. EXT_ Group: This group constitutes the most important group for the model so far, as it contains the credit scores from three different external sources for each client. Credit scores are a huge part of the decision making process when it comes to loans and this group is therefore extremely important.

There are 3 sources. They each have missing data, but at different percentages:

<p align="center"><img src="images/image-14.png" alt="ext missing data" width="200" style="height:auto;"></p>

Let's see what the correlation is like:

<p align="center"><img src="images/image-15.png" alt="ext"></p>

So far this is the most correlated group, and there is a degree of linearity here whereby the higher the credit score given, the less likely the client will default (belong to group 1).

To summarize, the above-mentioned features are found to be among the most important ones for the model, and I find them quite intuitively interpretable as well. After the preprocessing of the data, and the inclusion of the two new features, the new train and test sets are ready for the next step.

### Feature engineering part

In this part I created two more features called `PREVIOUS_ACTIVE_LOANS` and `PREVIOUS_LOAN_COUNTS`. The latter contains the number of loans recorded by the credit bureau, and the former tells us how many of those loans are still active.

Here's a generalization of their relationship with the target: If a client has many previous loans they are seen as trustable and it indicates that they haven't defaulted on loans so far. On the other hand, if a client has many active loans, it indicates that they are likely to default on future loans, because having too many loans to pay at once is quite hard to manage.

<div style="display: flex; justify-content: center;">
<img src="images/image-16.png" alt="ext">
<img src="images/image-17.png" alt="ext">
</div>


## Part 2: Model selection, training and tuning

The work for this part was all done in the `home_credit_model.ipynb` notebook.

In this part, I tested out a few decision-tree based models with different pipelines. However, among all of them my top performing model was an XGBoost Classifier model. 

Below is a representation of the pipeline used:

<p align="center"><img src="images/image.png" alt="Model" width="600" style="height:auto;"></p>

In this pipeline, the data that is fed goes through the following steps:

1. **ENCODING:** The categorical columns are split into binary (2 values only) and non-binary (more than 2 categories). The non-binary columns are one-hot encoded, meaning that for each category a new column is created with value 0 where the cateogry does not apply and 1 otherwize. The binary columns are converted into 0 and 1 intead of the specific names of their categories. The rest of the columns are already in numerical format and are therefore left unchanged.
2. **SELECTION:** The encoding almost doubles the amount of the initial columns present, but not all of them are important. Therefore, an untuned XGBoost classifier is fit to this data to learn which ones are the most important into making a good prediction. In the end only the most important (predictive) features are allowed to pass down the pipeline.
3. **THE MODEL**: In this step the XGBoost classifier is fit to the data and is ready to predict the target. This model has its hyperparameters tuned to optimize its performance.

**The results:**

When tested against the hold-out (test set):

<p align="center"><img src="images/image-18.png" alt="Model" width="250" style="height:auto;"></p>

The classification report:

<p align="center"><img src="images/image-19.png" alt="Model" width="450" style="height:auto;"></p>

The confusion matrix:

<p align="center"><img src="images/image-20.png" ></p>

Given the class imbalance in the dataset and the few number of clients who defaulted on the loan (class 1), the model performed quite well. I even submitted the predicted probabilities (not just the class) for class 1 to the kaggle competition and I got a score of 0.704 which reaches the goal that I was initially trying to achieve.

## Part 3: Deployment

The work for this part was done party in the `/app` folder where the app.py is the streamlit application which utilizes the model I trained to make a prediction. The whole folder is put inside a docker image which sets the conditions for a container. 

A docker container is a basic OS (linux) environment that installs all the necessary packages and dependencies to run the application. It is very similar to a virtual environment but it takes less space and it's easier to run and manage. 

The docker image was pushed to Google Cloud Platform where a container was then created and made to run in the cloud. It can be reached at the following link: [APPLICATION](https://loan-image-570295047264.europe-west1.run.app)

The app requests the user to upload a CSV file with the same structure as the one used to train the model:


<p align="center"><img src="images/image-21.png" alt="Model" width="600" style="height:auto;"></p>

Afterwards, it displays a preview of the uploaded data file itself, and once the predictions are done it displays the results in a downloadable file:


<p align="center"><img src="images/image-22.png" alt="Model" width="600" style="height:auto;"></p>
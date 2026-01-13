import scipy.stats as stats
from sklearn.feature_selection import chi2
from tqdm import tqdm
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import (
    IsolationForest,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer,
    OrdinalEncoder,
)
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer, KNNImputer
from sklearn.model_selection import cross_validate, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

from sklearn import set_config
import warnings

if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"

warnings.filterwarnings("ignore")
set_config(transform_output="pandas")


# CODE CELL
def find_outliers_iqr(df: pd.DataFrame, summary_table=True) -> pd.DataFrame:
    """
    Identifies outliers in a DataFrame using the Interquartile Range (IQR) method.
    Parameters:
    df (pd.DataFrame): The input DataFrame containing numeric columns to check for outliers.
    Returns:
    pd.DataFrame: A DataFrame of the same shape as the input, with boolean values indicating
                  whether each value is an outlier (True) or not (False) for each numeric column.
    If summary_table is True, returns a summary table of outlier counts and percentages, instead.
    """

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    outliers_df = pd.DataFrame(index=df.index)
    for column in numeric_columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers_df[f"{column}"] = (df[column] < lower_bound) | (
            df[column] > upper_bound
        )

    if summary_table:
        outlier_summary = outliers_df.sum().reset_index()
        outlier_summary.columns = ["feature", "outlier count"]
        outlier_summary = outlier_summary[outlier_summary["outlier count"] > 0]
        outlier_summary["% of outliers"] = round(
            outlier_summary["outlier count"] / len(df) * 100, 2
        )
        return outlier_summary

    return outliers_df


# CODE CELL


def chi2_test(df, cat, target):
    result = chi2(df[cat], df[target])
    for i, stat in enumerate(zip(*result)):
        print(f"{cat[i]}: Chi2 Statistic = {stat[0]:.2f}, p-value = {stat[1]:.4f}")
        if stat[1] < 0.05:
            print(f"{cat[i]} is significantly associated with {target} (p < 0.05)\n")
        else:
            print(
                f"{cat[i]} is not significantly associated with {target} (p >= 0.05)\n"
            )


def mann_whitney_test(df, features, target):
    for feature in features:
        stat, p = stats.mannwhitneyu(
            df[feature][df[target] == 1].dropna(), df[feature][df[target] == 0].dropna()
        )
        print(f"{feature}: Statistic={stat}, p-value={p}")
        if p < 0.05:
            print(f"{feature} is statistically associated with {target} (p < 0.05).\n")
        else:
            print(
                f"{feature} is not statistically associated with {target} (p >= 0.05).\n"
            )


def mean_diff(x, y):
    return np.mean(x) - np.mean(y)


def calculate_ci(df, features, target, method="bootstrap"):
    for feature in features:
        group1 = df[df[target] == 1][feature]
        group1.fillna(group1.mean(), inplace=True)
        group2 = df[df[target] == 0][feature]
        group2.fillna(group2.mean(), inplace=True)
        if method == "bootstrap":
            ci = stats.bootstrap(
                (group1, group2),
                mean_diff,
                n_resamples=500,
                confidence_level=0.95,
                random_state=42,  # type: ignore
                method="percentile",
            )
            lower, upper = ci.confidence_interval
            if upper - lower > 0:
                print(
                    f"{feature} has a significant difference between the two groups: CI_Bootstrap = ({lower:.2f}, {upper:.2f})"
                )
            else:
                print(
                    f"{feature} does not have a significant difference between the two groups: CI_Bootstrap = ({lower:.2f}, {upper:.2f})"
                )
        elif method == "analytical":
            mean1 = np.mean(group1)
            mean2 = np.mean(group2)
            n1, n2 = len(group1), len(group2)
            var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

            delta = mean1 - mean2

            se = np.sqrt(var1 / n1 + var2 / n2)

            d_f = (var1 / n1 + var2 / n2) ** 2 / (
                ((var1 / n1) ** 2) / (n1 - 1) + ((var2 / n2) ** 2) / (n2 - 1)
            )

            alpha = 0.05
            t_crit = stats.t.ppf(1 - alpha / 2, d_f)
            lower = delta - t_crit * se
            upper = delta + t_crit * se

            if upper - lower > 0:
                print(
                    f"{feature} has a significant difference between the two groups: CI_Analytical = ({lower:.2f}, {upper:.2f})"
                )
            else:
                print(
                    f"{feature} does not have a significant difference between the two groups: CI_Analytical = ({lower:.2f}, {upper:.2f})"
                )


def do_hyp_test(df, features, target, type="chi2"):
    if type == "chi2":
        print("Hypothesis testing for categorical values:")
        print("-" * 50)
        chi2_test(df, features, target)
    elif type == "mann-whitney":
        print("Hypothesis testing for numerical values:")
        print("-" * 50)
        print("Using Mann-Whitney U test:")
        mann_whitney_test(df, features, target)
        print("-" * 50)
        print("Verifying using Confidence Intervals: \n")
        print("Using the Analytical method:")
        calculate_ci(df, features, target, "analytical")
        print("\n")
        print("Using the Bootstrap method:")
        calculate_ci(df, features, target, "bootstrap")


def annotate_bars(ax):
    for p in ax.patches:
        height = p.get_height()
        if height == 0:
            continue
        ax.annotate(
            f"{height:.1f}%",
            (p.get_x() + p.get_width() / 2, height),
            ha="center",
            va="bottom",
        )


### CODE CELL
def conditional_imputer(dataframe):
    df = dataframe.copy()
    cat = df.select_dtypes(include=["object", "category"]).columns
    num = df.select_dtypes(include=np.number).columns

    simple_imputer = SimpleImputer(strategy="most_frequent")
    constant_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")

    for column in cat:
        null_size = df[column].isna().sum().sum()
        if null_size > 0.2:
            df[column] = constant_imputer.fit_transform(df[[column]]).astype("category")
        else:
            df[column] = simple_imputer.fit_transform(df[[column]]).astype("category")

    iterative_imputer = IterativeImputer(
        estimator=DecisionTreeRegressor(random_state=42),
        max_iter=3,
        random_state=42,
        n_nearest_features=10,
        tol=1e-3,
    )
    knn_imputer = KNNImputer(n_neighbors=5)

    # df[num] = iterative_imputer.fit_transform(df[num]) #it takes so long, I need another strategy

    return df


def conditional_encoder(dataframe):
    df = dataframe.copy()
    cat = df.select_dtypes(include=["object", "category"])
    binary = cat.columns[cat.nunique() == 2]
    non_binary = cat.columns[cat.nunique() != 2]

    encoder = ColumnTransformer(
        transformers=[
            ("binary", OrdinalEncoder(), binary),
            (
                "non_binary",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                non_binary,
            ),
        ],
        remainder="passthrough",
    )

    df = encoder.fit_transform(df)

    return df


def detect_anomalies(dataframe):
    anomaly_df = dataframe.copy()
    detector = IsolationForest(random_state=42, n_estimators=150)
    detector.fit(anomaly_df)
    anomaly_df["anomaly"] = detector.predict(anomaly_df)
    return anomaly_df.replace({-1: 1, 1: 0})


### CODE CELL
def conditional_transformer(dataframe):
    df = dataframe.copy()
    df = conditional_imputer(df)
    df = conditional_encoder(df)
    df = detect_anomalies(df)
    return df

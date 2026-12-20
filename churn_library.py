"""
Predict which credit card customers will churn.

Turn churn_library.ipynb into functions that load data, save EDA charts, encode categories, train two models, and save the models and every result image to folders.

Author: Sharina V. Jones
Date: 2026-12-18
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sns.set_theme()

EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"

# Utilities
def create_output_directories():
    """
    Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

def save_figure(pth):
    """
    Save the current figure to path and close it.

    input:
        pth: file path for the image, ending in .png
    output:
        None
    """
    plt.tight_layout()
    plt.savefig(pth)
    plt.close()

def import_data(pth):
    """
    Return a dataframe for the csv found at pth, with 0/1 Churn column.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth, index_col=0)
    df['Churn'] = df['Attrition_Flag'].apply(
        lambda val: 0 if val == 'Existing Customer' else 1)
    return df


def perform_eda(df):
    """
    Perform EDA on df and save figures to EDA_DIR.

    input:
            df: pandas dataframe from import_data
    output:
            None
    """
    create_output_directories()

    plt.figure(figsize=(20,10)) 
    df['Churn'].hist()
    plt.title("Active (0) and cancelled (1) subscribers")
    save_figure(os.path.join(EDA_DIR, "cancelled_hist.png"))

    plt.figure(figsize=(20,10))     
    df['Customer_Age'].hist()
    plt.title("Customer age")    
    save_figure(os.path.join(EDA_DIR, "customer_age_hist.png"))

    plt.figure(figsize=(20,10))
    df.Marital_Status.value_counts(normalize=True).plot(kind='bar') 
    plt.title("Marital status")    
    save_figure(os.path.join(EDA_DIR, "marital_status_bar.png"))

    plt.figure(figsize=(20,10)) 
    sns.histplot(df['Total_Trans_Ct'], stat='density', kde=True)
    plt.title("Total transaction count")    
    save_figure(os.path.join(EDA_DIR, "total_trans_ct_density.png"))

    plt.figure(figsize=(20, 10))
    numbers = df.select_dtypes(include='number').drop(columns="CLIENTNUM")
    sns.heatmap(numbers.corr(), annot=False, cmap="Dark2_r", linewidths=2)
    plt.title("Correlation heatmap")    
    save_figure(os.path.join(EDA_DIR, "heatmap.png"))

    df.groupby("Contacts_Count_12_mon")["Churn"].mean().plot(kind="bar")
    plt.title("Churn rate by support calls in the last 12 months")
    plt.ylabel("Share churned")
    save_figure(os.path.join(EDA_DIR, "contact_churn_rate.png"))

def encoder_helper(df, category_lst, response):
    """
    Encode categorical features.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            response: response column name
    output:
            df: updated dataframe
    """
    # TODO: implement
    pass


def perform_feature_engineering(df, response):
    """
    Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
    output:
              x_train, x_test, y_train, y_test
    """
    # TODO: implement
    pass


def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """
    Save classification reports as images.

    input:
            predictions and labels
    output:
            None
    """
    create_output_directories()

    # TODO: implement
    pass


def feature_importance_plot(model, x_data, output_pth):
    """
    Save feature importance plot.

    input:
            model, x_data, output path
    output:
            None
    """
    # TODO: implement
    pass


def train_models(x_train, x_test, y_train, y_test):
    """
    Train models and save outputs.

    input:
            train/test data
    output:
            None
    """
    create_output_directories()

    # TODO: implement
    pass


if __name__ == "__main__":
    create_output_directories()

    df = import_data(DATA_PATH)

    perform_eda(df)

    category_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
    ]

    df = encoder_helper(df, category_columns, "Churn")
    x_train, x_test, y_train, y_test = perform_feature_engineering(df, "Churn")
    train_models(x_train, x_test, y_train, y_test)

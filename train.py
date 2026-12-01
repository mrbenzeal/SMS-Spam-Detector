"""Importing The Python tools For My 'train' Script"""
import json # Import the json module, which provides functions for working with JSON data. It allows you to parse JSON strings into Python objects and convert Python objects into JSON strings.
import re # Import the re module, which provides support for regular expressions in Python. It allows you to perform pattern matching and text manipulation using regular expression syntax.
import string # Import the string module, which provides a collection of string constants and utility functions for string manipulation. It includes predefined character sets like ascii_letters, digits, punctuation, and whitespace, which can be useful for text processing tasks.
import zipfile # Import the zipfile module, which provides tools for creating, reading, writing, and extracting ZIP files in Python. It allows you to work with compressed archives and manage their contents programmatically.
from urllib.request import urlretrieve # Import the urlretrieve function from the urllib.request module, which allows you to download files from a specified URL and save them to a local file. It is commonly used for retrieving data from the internet in Python scripts.
import pandas as pd # Import the pandas library, which is a powerful data manipulation and analysis library for Python. It provides data structures like DataFrames and Series that make it easy to work with structured data, perform data cleaning, transformation, and analysis tasks efficiently.
import numpy as np # Import the numpy library, which is a fundamental package for numerical computing in Python. It provides support for large, multi-dimensional arrays and matrices, along with a collection of mathematical functions to operate on these arrays efficiently.
import matplotlib.pyplot as plt # Import the pyplot module from the matplotlib library, which is a popular data visualization library in Python. It provides a MATLAB-like interface for creating static, animated, and interactive visualizations, including line plots, scatter plots, bar charts, histograms, and more.
import joblib # Import the joblib library, which is a Python library for efficiently serializing and deserializing Python objects, often used for saving and loading machine learning models. It provides a simple way to persist models and other large data structures to disk for later use.
from sklearn.pipeline import Pipeline # Import the Pipeline class from the sklearn.pipeline module, which is part of the scikit-learn library. The Pipeline class allows you to create a sequence of data processing steps, including preprocessing and model training, into a single object. It helps streamline the workflow and ensures that the same transformations are applied consistently during training and prediction.
from sklearn.feature_extraction.text import TfidfVectorizer # Import the TfidfVectorizer class from the sklearn.feature_extraction.text module, which is part of the scikit-learn library. The TfidfVectorizer is used to convert a collection of raw text documents into a matrix of TF-IDF (Term Frequency-Inverse Document Frequency) features. It is commonly used in natural language processing tasks to represent text data in a numerical format suitable for machine learning algorithms.
from sklearn.naive_bayes import MultinomialNB # Import the MultinomialNB class from the sklearn.naive_bayes module, which is part of the scikit-learn library. The MultinomialNB is a Naive Bayes classifier specifically designed for multinomially distributed data, such as text classification tasks. It is commonly used for spam detection, sentiment analysis, and other text classification problems.
from sklearn.linear_model import LogisticRegression # Import the LogisticRegression class from the sklearn.linear_model module, which is part of the scikit-learn library. The LogisticRegression class implements logistic regression, a widely used statistical model for binary classification tasks. It estimates the probability of a binary outcome based on input features and can be used for tasks such as spam detection, customer churn prediction, and more.
from sklearn.model_selection import train_test_split # Import the train_test_split function from the sklearn.model_selection module, which is part of the scikit-learn library. The train_test_split function is used to split a dataset into training and testing subsets. It allows you to randomly partition the data into separate sets for model training and evaluation, ensuring that the model is trained on one portion of the data and tested on another to assess its performance.
from sklearn.metrics import precision_score,recall_score,accuracy_score,confusion_matrix,ConfusionMatrixDisplay # Import various evaluation metrics and functions from the sklearn.metrics module, which is part of the scikit-learn library. These metrics include precision_score, recall_score, accuracy_score, confusion_matrix, and ConfusionMatrixDisplay. They are used to assess the performance of classification models by calculating precision, recall, accuracy, and generating confusion matrices for visualizing the model's predictions against the true labels.
from sklearn.base import clone # Import the clone function from the sklearn.base module, which is part of the scikit-learn library. The clone function creates a deep copy of an estimator object, allowing you to create multiple instances of the same model with the same hyperparameters. It is useful for creating independent copies of models for tasks such as cross-validation or ensemble learning.
from pathlib import Path # Import the Path class from the pathlib module, which provides an object-oriented interface for working with file system paths. It allows you to manipulate and interact with file paths in a more intuitive way compared to traditional string-based methods. The Path class provides methods for creating, reading, writing, and navigating directories and files in a platform-independent manner.

"""My Project Folders & File Paths"""
BASE = Path(__file__).resolve().parent # Create a Path object representing the base directory of the current script. The __file__ variable contains the path to the current script, and resolve() returns the absolute path. The parent attribute retrieves the parent directory of the script, which is assigned to the BASE variable. This allows you to work with file paths relative to the script's location, making it easier to manage data and artifacts in a structured manner.
DATA = BASE / "data" # Create a Path object representing the "data" directory within the base directory. The / operator is used to concatenate paths in a platform-independent way. This allows you to organize and store data files in a dedicated directory relative to the script's location.
ART = BASE / "artifacts" # Create a Path object representing the "artifacts" directory within the base directory. Similar to the DATA variable, this allows you to organize and store artifacts, such as trained models, evaluation metrics, and visualizations, in a dedicated directory relative to the script's location.
ART.mkdir(parents=True, exist_ok=True) # Create the "artifacts" directory if it does not already exist. The mkdir() method creates the directory, and the parents=True argument allows the creation of any necessary parent directories. The exist_ok=True argument prevents raising an error if the directory already exists. This ensures that the artifacts directory is available for storing model outputs and other related files.
DATA.mkdir(parents=True, exist_ok=True) # Create the "data" directory if it does not already exist. Similar to the ART.mkdir() line, this ensures that the data directory is available for storing datasets and other related files. The parents=True argument allows the creation of any necessary parent directories, and exist_ok=True prevents raising an error if the directory already exists.

"""My Dataset location"""
URL="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip" # Define a constant variable URL that holds the URL of the UCI SMS Spam Collection dataset. This URL points to a ZIP file containing the dataset, which can be downloaded and extracted for use in the project. The dataset is commonly used for text classification tasks, specifically for detecting spam messages in SMS data.

"""Defining My 'clean_text' Function"""
def clean_text(s): # Define a function clean_text that takes a string s as input and performs text cleaning operations. The function uses a regular expression to remove any characters that are not lowercase letters, digits, or whitespace. It converts the string to lowercase, removes leading and trailing whitespace, and returns the cleaned string. This function is useful for preprocessing text data before feeding it into machine learning models, as it helps standardize the input and reduce noise in the data.
    return re.sub(r"[^a-z0-9\s]"," ",str(s).lower()).strip() # Use a regular expression to replace any character that is not a lowercase letter, digit, or whitespace with a space. The str(s).lower() converts the input string to lowercase, and .strip() removes leading and trailing whitespace. The cleaned string is returned as the output of the function.

"""Defining My 'load_data' Function"""
def load_data(): # Define a function load_data that loads the SMS Spam Collection dataset from a local file or downloads it from the specified URL if it does not exist. The function checks if the dataset file exists in the "data" directory, and if not, it downloads the ZIP archive, extracts the dataset, and saves it to the "data" directory. It then reads the dataset into a pandas DataFrame, cleans the text messages using the clean_text function, filters out any invalid or duplicate entries, and returns the cleaned DataFrame for further processing and analysis.
    path=DATA/"SMSSpamCollection" # Create a Path object representing the "SMSSpamCollection" file within the "data" directory. This file is expected to contain the SMS Spam Collection dataset, which will be loaded and processed by the load_data function.
    
    if not path.exists(): # Check if the "SMSSpamCollection" file exists in the "data" directory. If the file does not exist, the code inside the if block will be executed to download and extract the dataset from the specified URL.
        archive=DATA/"sms_spam_collection.zip" # Create a Path object representing the ZIP archive file "sms_spam_collection.zip" within the "data" directory. This file will be used to store the downloaded dataset archive if it does not already exist.
        try: # Attempt to execute the code block that downloads and extracts the dataset. If any exceptions occur during this process, they will be caught and handled in the except block.
            if not archive.exists():urlretrieve(URL,archive) # Check if the ZIP archive file "sms_spam_collection.zip" exists in the "data" directory. If it does not exist, use the urlretrieve function to download the dataset from the specified URL and save it to the archive path. This ensures that the dataset is available for extraction and further processing.
            with zipfile.ZipFile(archive) as z:path.write_bytes(z.read("SMSSpamCollection")) # Open the downloaded ZIP archive using the zipfile.ZipFile context manager. Read the contents of the "SMSSpamCollection" file from the archive and write it to the specified path in the "data" directory. This extracts the dataset from the ZIP file and saves it as a separate file for further processing.
        except Exception as exc:raise RuntimeError("Download UCI SMS Spam Collection archive and extract SMSSpamCollection into data/") from exc # If any exceptions occur during the download or extraction process, raise a RuntimeError with a message indicating that the user should manually download the UCI SMS Spam Collection archive and extract the "SMSSpamCollection" file into the "data" directory. The original exception is included as the cause of the RuntimeError for debugging purposes.
    
    df=pd.read_csv(path,sep="\t",header=None,names=["label","message"],encoding="latin-1",on_bad_lines="skip")
    
    df=df[df.label.isin(["ham","spam"])].dropna(subset=["message"]).drop_duplicates(subset=["message"])
    
    df["clean_message"]=df.message.map(clean_text);df=df[df.clean_message.str.len()>0]
    
    return df

"""Defining My 'main' Function"""
def main():
    df=load_data();print("Shape:",df.shape,"\nMissing:\n",df.isna().sum().to_string())
    
    fig,ax=plt.subplots(figsize=(5,4));df.label.value_counts().plot.bar(ax=ax);ax.set(title="SMS class balance",ylabel="Messages");fig.tight_layout();fig.savefig(ART/"eda_class_balance.png",dpi=140);plt.close(fig)
    
    y=(df.label=="spam").astype(int);xtrain,xtest,ytrain,ytest=train_test_split(df.clean_message,y,test_size=.2,random_state=42,stratify=y)
    
    candidates={"multinomial_nb":MultinomialNB(),"logistic_regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42)}
    
    reports={};fitted={}
    for name,est in candidates.items():
        model=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),("classifier",clone(est))]);model.fit(xtrain,ytrain)
        pred=model.predict(xtest)
        reports[name]={"accuracy":float(accuracy_score(ytest,pred)),"spam_precision":float(precision_score(ytest,pred,zero_division=0)),"spam_recall":float(recall_score(ytest,pred,zero_division=0)),"confusion_matrix":confusion_matrix(ytest,pred,labels=[0,1]).tolist()}
        fitted[name]=model
    
    best=max(reports,key=lambda k:(reports[k]["spam_precision"],reports[k]["spam_recall"]))
    
    joblib.dump(fitted[best],ART/"model.joblib")
    
    ConfusionMatrixDisplay.from_predictions(ytest,fitted[best].predict(xtest),display_labels=["Ham","Spam"],cmap="Blues");plt.title("Held-out confusion matrix");plt.tight_layout();plt.savefig(ART/"confusion_matrix.png",dpi=140);plt.close()
    
    report={"dataset_rows_after_cleaning":len(df),"selected_model":best,"evaluation":reports,"split":"80/20 stratified holdout, random_state=42","limitations":"English historical SMS; patterns change and adversarial texts can bypass this model. Confidence is an uncalibrated model estimate."}
    
    (ART/"metrics.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

"""The Main Entry Point Of My Script"""
if __name__=="__main__":main()

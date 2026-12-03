"""Importing The Python Tools For My 'train' Script"""
import json 
import re 
import string 
import zipfile 
from urllib.request import urlretrieve 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import joblib 
from sklearn.pipeline import Pipeline 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import precision_score,recall_score,accuracy_score,confusion_matrix,ConfusionMatrixDisplay 
from sklearn.base import clone 
from pathlib import Path 

"""My Project Folders & File Paths"""
BASE = Path(__file__).resolve().parent 
DATA = BASE / "data" 
ART = BASE / "artifacts" 
ART.mkdir(parents=True, exist_ok=True) 
DATA.mkdir(parents=True, exist_ok=True) 

"""My Dataset location"""
URL="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip" 

"""Defining My 'clean_text' Function"""
def clean_text(s): 
    return re.sub(r"[^a-z0-9\s]"," ",str(s).lower()).strip() 

"""Defining My 'load_data' Function"""
def load_data(): 
    path=DATA/"SMSSpamCollection" 
    
    if not path.exists(): 
        archive=DATA/"sms_spam_collection.zip"
        try: 
            if not archive.exists():urlretrieve(URL,archive) 
            with zipfile.ZipFile(archive) as z:path.write_bytes(z.read("SMSSpamCollection")) 
        except Exception as exc:raise RuntimeError("Download UCI SMS Spam Collection archive and extract SMSSpamCollection into data/") from exc 
    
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

"""Condition For The Main Entry Point Of My Script"""
if __name__=="__main__":
    main()

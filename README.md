# SMS Spam Detection Using Natural Language Processing

![Python](https://img.shields.io/badge/Python-ML-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red) ![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Obinna Ani · [@mrbenzeal](https://github.com/mrbenzeal)  
**Programme:** Tech4Youth AI & Machine Learning — TechQuest STEM Academy  
**Category:** NLP / binary classification

[Application demo](https://sms-spam-detector-by-mrbenzeal.streamlit.app) · [Training code](https://github.com/mrbenzeal/SMS-Spam-Detector/blob/main/train.py) · [Evaluation evidence](https://github.com/mrbenzeal/SMS-Spam-Detector/blob/main/artifacts/metrics.json)

## Project overview

A text classification application that distinguishes spam from legitimate English SMS messages using TF-IDF and classical machine learning.

## Business problem

Unsolicited and deceptive SMS messages create security and productivity risks. Automated text screening can flag suspicious messages for further review.

## Objectives

- Clean and vectorize text.
- Compare nlp classifiers.
- Evaluate false positives and missed spam.
- Create an interactive message screening tool..

## Dataset and features

- Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- Records used: 5,167 after cleaning
- Inputs: English SMS text.
- Target: ham or spam.

## Technology stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Joblib, Jupyter Notebook, Streamlit and GitHub.

## Methodology

Remove invalid labels, missing messages and duplicate messages; lowercase and remove non-alphanumeric punctuation; use a stratified 80/20 split with seed 42. Fit TF-IDF with unigrams and bigrams, minimum document frequency 2 and sublinear term frequency within each model pipeline.

The training script generates reusable model artifacts and evaluation evidence. The Streamlit interface loads the saved model for interactive inference.

## Model comparison and results

| Model | Accuracy | Positive-class precision | Positive-class recall |
| --- | --- | --- | --- |
| Multinomial Naive Bayes | 96.81% accuracy | 100.00% precision | 74.81% recall |
| Logistic Regression | 98.26% accuracy | 91.85% precision | 94.66% recall |

**Selected model:** Multinomial Naive Bayes.

Selection prioritizes spam precision, then recall. No legitimate messages were incorrectly flagged in the saved test results, but 33 of 131 spam messages were missed. Logistic Regression offers a stronger recall/accuracy trade-off if missing spam is more costly.

Results are from the repository's [saved evaluation report](artifacts/metrics.json). For supervised models, the holdout was also used to compare candidates; an independent final test or cross-validation would provide stronger evidence.

## Visualization

![Project analysis](artifacts/eda_class_balance.png)

## Application demonstration

[Open Streamlit application](https://sms-spam-detector-by-mrbenzeal.streamlit.app). Enter a sample English SMS and submit it for a ham/spam classification. Avoid entering private messages.

The URL is listed in the original repository; I checked public access before sharing.

## Repository structure

```text
SMS-Spam-Detector/
├── analysis.ipynb       # Exploratory analysis and workflow
├── train.py             # Preprocessing, model fitting and evaluation
├── streamlit_app.py     # Interactive application
├── requirements.txt     # Python dependencies
├── artifacts/           # Saved model, metrics and figures
├── data/                # Downloaded zipped archive and unzipped sms spam collection dataset
├── README.md            # Project documentation
└── LICENSE              # MIT license
```

## Run locally

```bash
git clone https://github.com/mrbenzeal/SMS-Spam-Detector.git
cd SMS-Spam-Detector
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python train.py
py -m streamlit run streamlit_app.py
```

Open `analysis.ipynb` in Jupyter to explore the workflow. If dataset retrieval fails, consult the dataset source and training script for the expected file location. Only load trusted Joblib artifacts.

## Deployment

In Streamlit Community Cloud, select this repository, the `main` branch and `streamlit_app.py`. Ensure dependencies and generated model artifacts are present. Verify public permissions and test a sample input.

## Limitations and responsible use

Historical English text may not represent new scams, other languages or adversarial messages. Model confidence is not a security guarantee.

## Future improvements

Evaluate current multilingual spam, tune thresholds, compare additional text models and monitor drift.

##  :movie_camera: Video Demo
- After a brief introduction, let's dive a little deeper into the project.
- Here is the walkthrough of the SMS Spam Detection project.

https://github.com/user-attachments/assets/c8f2a6b7-1052-4af4-9800-438152ec6f5d

<p align="center">Video Demonstration</p>

## Author and license

I am **Obinna Ani**, an aspiring AI/ML practitioner seeking internship opportunities to apply and strengthen my skills in data analysis, model development and practical AI solutions.

GitHub: [mrbenzeal](https://github.com/mrbenzeal). 
Code is licensed under the [MIT License](LICENSE); dataset terms are separate.

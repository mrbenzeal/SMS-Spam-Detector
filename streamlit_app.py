"""Importing The Python tools For My 'streamlit_app' Script"""
import re # The re module provides support for regular expressions in Python. It allows you to perform pattern matching, searching, and manipulation of strings based on specific patterns.
import streamlit as st # Streamlit is an open-source Python library that allows you to create interactive web applications for data science and machine learning projects with minimal effort. It provides a simple way to build user interfaces and visualize data.
import joblib # Joblib is a library for efficiently serializing and deserializing Python objects, often used for saving and loading machine learning models.
from pathlib import Path # The pathlib module provides an object-oriented interface for working with file system paths. It allows you to manipulate and interact with file paths in a more intuitive way compared to traditional string-based methods.

"""Loading Of The Trained Model & The Full Backend Of The 'streamlit_app' """
st.set_page_config(page_title="SMS Spam Detector",page_icon="📩") # Set the page configuration for the Streamlit app, including the title and icon
st.title("📩 SMS spam detector") # Set the title of the Streamlit app
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") # Set the caption for the Streamlit app
@st.cache_resource # Cache the model loading function to improve performance by avoiding reloading the model on every interaction

def model():return joblib.load(Path(__file__).parent/"artifacts/model.joblib") # Load the machine learning model from a joblib file located in the "artifacts" directory relative to the current script's location

def clean(s):return re.sub(r"[^a-z0-9\s]"," ",s.lower()).strip() # Define a function to clean the input string by converting it to lowercase, removing non-alphanumeric characters (except spaces), and stripping leading/trailing whitespace

with st.form("sms"): # Create a form in the Streamlit app for user input
    message=st.text_area("Paste an English SMS",height=140,placeholder="Your message goes here...") # Create a text area for the user to input an English SMS message, with a specified height and placeholder text
    submitted=st.form_submit_button("Check message") # Create a submit button for the form that triggers the spam detection when clicked

if submitted: # If the form is submitted, execute the following code block
    if not message.strip():st.warning("Enter a message before predicting.") # If the input message is empty or contains only whitespace, display a warning message prompting the user to enter a message before making a prediction
    else: # If the input message is not empty, execute the following code block
        probability=float(model().predict_proba([clean(message)])[0,1]);label="Spam" if probability>=.5 else "Not spam" # Predict the probability of the message being spam using the loaded model, and determine the label based on whether the probability is greater than or equal to 0.5
        st.metric("Prediction",label);st.metric("Estimated spam probability",f"{probability:.1%}") # Display the prediction label and the estimated spam probability as metrics in the Streamlit app
        st.info("Risk estimate, not a guarantee. The model uses only the displayed message.") # Display an informational message indicating that the risk estimate is not a guarantee and that the model uses only the displayed message
        st.divider() # Add a visual divider in the Streamlit app
        st.metric("Classification",label);st.metric("Estimated confidence in this label",f"{(probability if label=='Spam' else 1-probability):.1%}") # Display the classification label and the estimated confidence in this label as metrics in the Streamlit app
        st.info("Never rely on this classifier alone to decide whether a link, payment request or message is safe.") # Display an informational message indicating that the classifier should not be relied upon alone to make decisions about the safety of links, payment requests, or messages

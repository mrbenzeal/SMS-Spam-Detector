"""Importing The Python Tools For My 'streamlit_app' Script"""
import re 
import streamlit as st 
import joblib 
from pathlib import Path 

#Loading Of The Trained Model & The Full Backend Of The streamlit_app
st.set_page_config(page_title="SMS Spam Detector",page_icon="📩") 
st.title("📩 SMS spam detector") 
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") 
@st.cache_resource 

def model():return joblib.load(Path(__file__).parent/"artifacts/model.joblib") 

def clean(s):return re.sub(r"[^a-z0-9\s]"," ",s.lower()).strip() 

with st.form("sms"): 
    message=st.text_area("Paste an English SMS",height=140,placeholder="Your message goes here...") 
    submitted=st.form_submit_button("Check message") 

if submitted:
    if not message.strip():st.warning("Enter a message before predicting.") 
    else: 
        probability=float(model().predict_proba([clean(message)])[0,1]);label="Spam" if probability>=.5 else "Not spam" 
        st.metric("Prediction",label);st.metric("Estimated spam probability",f"{probability:.1%}") 
        st.info("Risk estimate, not a guarantee. The model uses only the displayed message.") 
        st.divider() # Add a visual divider in the Streamlit app
        st.metric("Classification",label);st.metric("Estimated confidence in this label",f"{(probability if label=='Spam' else 1-probability):.1%}") 
        st.info("Never rely on this classifier alone to decide whether a link, payment request or message is safe.") 

import streamlit as st
import pickle
import string

st.markdown("""
## 🔍 Fake Job Posting Detector

This app uses TF-IDF vectorization and Logistic Regression 
to detect fraudulent job postings.

- Dataset: 17,000+ job listings  
- Imbalance handled using SMOTE  
- Model accuracy: ~98%  
""")


# st.title("Fake Job Posting Detector")
job_text=st.text_area("Paste the job posting here: ")

if st.button("Check Job"):

    #this will clean the input
    job_text_clean = job_text.lower()
    job_text_clean = job_text_clean.translate(str.maketrans('', '', string.punctuation))
    #load saved model & TF-IDF
    tfidf = pickle.load(open("tfidf.pkl", "rb"))
    model = pickle.load(open("model.pkl", "rb"))

    #transform input and predict
    job_vect = tfidf.transform([job_text_clean])

    proba = model.predict_proba(job_vect)[0]  
    st.write(f"Prediction probability: Real: {proba[0]:.2f}, Fake: {proba[1]:.2f}")

    prediction = model.predict(job_vect)[0]

    # st.write("Raw probabilities:", proba)

    # prediction = model.predict(job_vect)[0]
    # st.write("Raw prediction:", prediction)


    if prediction == 1:
        st.error("This job posting is likely FAKE!")
    else:
        st.success("This job posting looks REAL!")


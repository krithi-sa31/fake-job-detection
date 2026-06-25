# Fake Job Posting Detection using Machine Learning

## 🚀 Live Demo

Try the deployed application here:

[Fake Job Detection App](https://fake-job-detection-zizt3t2f94zfwynxwxz6m7.streamlit.app/)

## 📌 Project Overview
Online job portals often contain fraudulent job postings designed to scam applicants.  
This project builds a Machine Learning model to automatically detect whether a job posting is real or fake.

The final solution includes:
- Data preprocessing and cleaning
- Handling class imbalance using SMOTE
- TF-IDF text vectorization
- Logistic Regression classification
- A deployed Streamlit web application

## 📊 Dataset

- Source: Public fake job postings dataset
- Total records: 17,000+ job listings
- Target variable: 
  - 0 → Real job
  - 1 → Fraudulent job

The dataset contains:
- Job title
- Company profile
- Job description
- Requirements
- Benefits
- Employment type and other metadata

For modeling, relevant text fields were combined into a single feature for text processing.

## ⚙️ Methodology

### 1. Data Preprocessing
- Combined relevant text fields into a single feature
- Converted text to lowercase
- Removed punctuation
- Applied TF-IDF vectorization (top 5000 features)

### 2. Handling Class Imbalance
The dataset was highly imbalanced (very few fraudulent jobs).  
To address this, SMOTE (Synthetic Minority Over-sampling Technique) was applied to balance the training data.

### 3. Model Training
Two models were evaluated:
- Logistic Regression
- Random Forest

Logistic Regression with SMOTE provided the best balance between precision and recall for detecting fraudulent jobs.

### 4. Model Evaluation
Evaluation metrics used:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 📈 Model Performance

Final Model: Logistic Regression with SMOTE

Test Set Results:

- Accuracy: ~98%
- Fraud Detection Recall: ~87%
- Fraud Detection Precision: ~70%
- F1-Score (Fraud Class): ~0.78

The model achieves high overall accuracy while significantly improving recall for the minority (fraudulent) class using SMOTE.

This ensures that most fraudulent job postings are correctly identified.

## 💻 Web Application

A Streamlit web application was built to allow users to:

- Paste a job posting
- Instantly receive a prediction (Real or Fake)
- View model confidence score

The app loads the trained TF-IDF vectorizer and Logistic Regression model to perform real-time inference.

## 🚀 How to Run the Project

1. Clone the repository:

   git clone <your-repo-link>

2. Navigate into the project folder:

   cd fake-job-detection
  
3. Install required dependencies:

   pip install -r requirements.txt
   
4. Run the Streamlit app:

   streamlit run fake_job_app.py
   
5. Open the local URL shown in the terminal (usually http://localhost:8501).

## 🔮 Future Improvements

- Deploy the application to Streamlit Cloud for public access
- Experiment with advanced NLP models (e.g., BERT)
- Add explainability features (e.g., SHAP values)
- Improve UI with better visualization and styling
- Train on more recent job posting datasets




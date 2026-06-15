# AI-Powered Product Review Sentiment Analyzer

## Overview

An AI-powered sentiment analysis application that analyzes customer reviews and classifies them as Positive, Negative, or Neutral using Natural Language Processing (NLP) and Machine Learning techniques.

The project includes:

* VADER Sentiment Analysis
* Logistic Regression
* Naive Bayes
* TF-IDF Vectorization
* Interactive Streamlit Dashboard
* Data Visualization

---

## Features

* Upload CSV files containing reviews
* Perform sentiment analysis
* Generate sentiment predictions
* View KPI metrics
* Visualize results using charts
* Generate Word Clouds
* Download analyzed results
* Compare Machine Learning models

---

## Tech Stack

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Scikit-Learn
* VADER Sentiment
* Matplotlib
* Seaborn
* WordCloud
* Streamlit

---

## Machine Learning Models

### Logistic Regression

Used for sentiment classification using TF-IDF features.

### Naive Bayes

Used as a baseline model for comparison.

---

## Dataset

IMDb 50K Movie Reviews Dataset

Source:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

---

## Project Structure

```text
Product-Review-Sentiment-Analyzer
│
├── data
│   └── reviews.csv
│
├── src
│   ├── sentiment_analyzer.py
│   └── train_model.py
│
├── models
├── outputs
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <repository-url>

cd Product-Review-Sentiment-Analyzer

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

---

## Run Streamlit Application

```bash
streamlit run app.py
```

---

## Project Workflow

1. Upload review dataset
2. Clean and process text
3. Convert text into TF-IDF vectors
4. Predict sentiment using trained ML model
5. Display analytics and visualizations
6. Download results

---

## Visualizations

* Bar Chart
* Pie Chart
* Word Cloud
* Confusion Matrix
* Model Comparison Chart

---
## Author

**Kohinoor Soni**

B.Tech Computer Science Engineering

KIIT University

---

## License

This project is developed for educational and academic purposes.

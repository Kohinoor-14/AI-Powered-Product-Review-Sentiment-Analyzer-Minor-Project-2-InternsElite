import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load Model
with open("models/best_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Product Review Sentiment Analyzer")
st.markdown("---")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(df)

    if "review" not in df.columns:

        st.error(
            "CSV must contain a column named 'review'"
        )

    else:

        reviews = df["review"].astype(str)

        review_vectors = vectorizer.transform(
            reviews
        )

        predictions = model.predict(
            review_vectors
        )

        df["Predicted Sentiment"] = predictions

        total_reviews = len(df)

        positive_count = (
            df["Predicted Sentiment"] == "positive"
        ).sum()

        negative_count = (
            df["Predicted Sentiment"] == "negative"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Reviews",
            total_reviews
        )

        col2.metric(
            "Positive",
            positive_count
        )

        col3.metric(
            "Negative",
            negative_count
        )

        st.markdown("---")

        st.subheader(
            "Prediction Results"
        )

        st.dataframe(df)

        sentiment_counts = (
            df["Predicted Sentiment"]
            .value_counts()
        )

        chart1, chart2 = st.columns(2)

        with chart1:

            fig1, ax1 = plt.subplots()

            ax1.bar(
                sentiment_counts.index,
                sentiment_counts.values
            )

            ax1.set_title(
                "Sentiment Distribution"
            )

            st.pyplot(fig1)

        with chart2:

            fig2, ax2 = plt.subplots()

            ax2.pie(
                sentiment_counts.values,
                labels=sentiment_counts.index,
                autopct="%1.1f%%"
            )

            ax2.set_title(
                "Sentiment Percentage"
            )

            st.pyplot(fig2)

        st.subheader("Word Cloud")

        text = " ".join(reviews)

        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color="white"
        ).generate(text)

        fig3, ax3 = plt.subplots(
            figsize=(10, 5)
        )

        ax3.imshow(wordcloud)
        ax3.axis("off")

        st.pyplot(fig3)

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Results",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

# Load Dataset
df = pd.read_csv("data/reviews.csv")

# Store Results
sentiments = []
positive_scores = []
negative_scores = []
neutral_scores = []
compound_scores = []

# Analyze Reviews
for review in df["review"]:

    score = analyzer.polarity_scores(review)

    positive_scores.append(score["pos"])
    negative_scores.append(score["neg"])
    neutral_scores.append(score["neu"])
    compound_scores.append(score["compound"])

    if score["compound"] >= 0.05:
        sentiments.append("Positive")

    elif score["compound"] <= -0.05:
        sentiments.append("Negative")

    else:
        sentiments.append("Neutral")

# Add Columns
df["Positive Score"] = positive_scores
df["Negative Score"] = negative_scores
df["Neutral Score"] = neutral_scores
df["Compound Score"] = compound_scores
df["Sentiment"] = sentiments

# Display Results
print("\nReview Sentiment Results:\n")
print(df)

print("\nDetailed Analysis:\n")
print(df.head())

# Save CSV
df.to_csv("outputs/sentiment_results.csv", index=False)

# Sentiment Counts
sentiment_counts = df["Sentiment"].value_counts()

print("\nSentiment Summary:")
print(sentiment_counts)

# Percentages
total_reviews = len(df)

print("\nSentiment Percentages:")

for sentiment, count in sentiment_counts.items():
    percentage = (count / total_reviews) * 100
    print(f"{sentiment}: {percentage:.2f}%")

# ==========================
# BAR CHART
# ==========================

plt.figure(figsize=(8, 5))

plt.bar(
    sentiment_counts.index,
    sentiment_counts.values
)

plt.title("Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.savefig("outputs/sentiment_distribution.png")
plt.close()

# ==========================
# PIE CHART
# ==========================

plt.figure(figsize=(7, 7))

plt.pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    autopct="%1.1f%%"
)

plt.title("Sentiment Percentage Distribution")

plt.savefig("outputs/sentiment_pie_chart.png")
plt.close()

# ==========================
# WORD CLOUD
# ==========================

all_reviews = " ".join(df["review"])

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(all_reviews)

plt.figure(figsize=(10, 5))

plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")

plt.title("Most Frequent Words in Reviews")

plt.savefig("outputs/wordcloud.png")
plt.close()

print("\nAll charts saved successfully!")
print("Check the outputs folder.")
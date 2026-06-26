import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("tweets.csv")

# Split data
X = data["Tweet"]
y = data["Sentiment"]

# Convert text into numbers
vectorizer = CountVectorizer()
X_vector = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vector, y)


print("--------------------------------")
print("Twitter Sentiment Analysis")
print("--------------------------------")

while True:
    tweet = input("\nEnter a tweet (or type exit): ")

    if tweet.lower() == "exit":
        break

    tweet_vector = vectorizer.transform([tweet])
    prediction = model.predict(tweet_vector)

    print("Predicted Sentiment:", prediction[0])
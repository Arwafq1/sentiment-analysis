from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
#Sample training data
texts=[ "I love this product, it's amazing!",
    "This is the best day of my life.",
    "I am very happy with the service.",
    "I hate this, terrible experience.",
    "Worst product ever, I am angry.",
    "This made me very upset and sad."]
labels=[1, 1, 1, 0, 0, 0]  # 1: Positive, 0: Negative
#Convert texts to TF-IDF features(numbers)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)
#Train a Logistic Regression model
model = LogisticRegression()
model.fit(X, labels)
#Function to predict sentiment of new texts
def predict_sentiment(new_texts):
    X_new = vectorizer.transform(new_texts)
    predictions = model.predict(X_new)
    return predictions
#Test the function# -------------------------------
# Run the prediction interactively
# -------------------------------

print("Model trained successfully!")

while True:
    user_input = input("\nEnter a sentence (or type 'quit'): ")

    if user_input.lower() == "quit":
        break

    result = predict_sentiment([user_input])
    print("Sentiment:", result[0])




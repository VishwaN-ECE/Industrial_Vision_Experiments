from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

text = [
    "I love this movie",
    "This movie is excellent",
    "I enjoyed the movie",
    "I hate this movie",
    "This movie is terrible",
    "I disliked the movie"
]

# 1 = Positive, 0 = Negative
y = [1, 1, 1, 0, 0, 0]

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(text)

model = MultinomialNB()
model.fit(X, y)

test = ["I love this excellent movie"]
test_X = tfidf.transform(test)

prediction = model.predict(test_X)

print("Positive Sentiment" if prediction[0] == 1 else "Negative Sentiment")
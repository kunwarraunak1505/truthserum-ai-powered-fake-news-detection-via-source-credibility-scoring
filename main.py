import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np

# Synthetic data representing news sources and their credibility (0: unreliable, 1: reliable)
data = {
    'source': ['SourceA', 'SourceB', 'SourceC', 'SourceD', 'SourceE', 'SourceF', 'SourceG', 'SourceH', 'SourceI', 'SourceJ'],
    'description': ['Often publishes biased articles', 'Known for fact-checking', 'Mixed reputation', 'Generally reliable', 'Highly questionable', 'Mostly accurate', 'Unreliable source', 'Credible news outlet', 'Sometimes inaccurate', 'Reliable source of information'],
    'credibility': [0, 1, 0.5, 1, 0, 1, 0, 1, 0.5, 1]
}

df = pd.DataFrame(data)

# Feature extraction using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['description'])
y = df['credibility']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Logistic Regression model (you can experiment with other models)
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy}")

#Example prediction for a new source
new_source = ["A source with a history of publishing false information"]
new_source_vec = vectorizer.transform(new_source)
prediction = model.predict(new_source_vec)
print(f"Prediction for new source: {prediction[0]}")

#Note: This is a simplified example.  Real-world applications require significantly more data and sophisticated feature engineering.  Error handling and more robust model selection are also crucial.
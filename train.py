# import pandas as pd
# from sklearn.preprocessing import LabelEncoder

# # Load Dataset
# df = pd.read_csv("mental_heath_unbanlanced.csv")

# # Encode Labels
# le = LabelEncoder()
# df["label"] = le.fit_transform(df["status"])

# # Features and Labels
# X = df["text"]
# y = df["label"]

# print("Features Shape:", X.shape)
# print("Labels Shape:", y.shape)

# print("\nLabel Mapping:")
# print(df[["status", "label"]].drop_duplicates())

#   Accuracy is 77.14% in below code using logistic regression -----

# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import classification_report, accuracy_score

# # Load Dataset
# df = pd.read_csv("mental_heath_unbanlanced.csv")

# # Encode Labels
# le = LabelEncoder()
# df["label"] = le.fit_transform(df["status"])

# # Features and Labels
# X = df["text"]
# y = df["label"]

# # Split Dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# print("Training samples:", len(X_train))
# print("Testing samples:", len(X_test))

# # Convert Text to Numbers
# vectorizer = TfidfVectorizer(
#     stop_words="english",
#     max_features=10000
# )

# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# print("\nTF-IDF completed!")

# # Train Model
# model = LogisticRegression(max_iter=1000)

# model.fit(X_train_vec, y_train)

# print("\nModel Training Completed!")

# # Predictions
# predictions = model.predict(X_test_vec)

# # Evaluation
# print("\nAccuracy:")
# print(accuracy_score(y_test, predictions))

# print("\nClassification Report:")
# print(classification_report(y_test, predictions))


#   accuracy 75% using below code using SVM --

# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.svm import LinearSVC
# from sklearn.metrics import classification_report, accuracy_score

# # Load Dataset
# df = pd.read_csv("mental_heath_unbanlanced.csv")

# # Encode Labels
# le = LabelEncoder()
# df["label"] = le.fit_transform(df["status"])

# # Features and Labels
# X = df["text"]
# y = df["label"]

# # Split Dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# print("Training samples:", len(X_train))
# print("Testing samples:", len(X_test))

# # Convert Text to Numbers
# vectorizer = TfidfVectorizer(
#     stop_words="english",
#     max_features=20000,
#     ngram_range=(1,2),
#     min_df=2
# )

# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# print("\nTF-IDF completed!")

# # Train Model
# model = LinearSVC()

# model.fit(X_train_vec, y_train)

# print("\nModel Training Completed!")

# # Predictions
# predictions = model.predict(X_test_vec)

# # Evaluation
# print("\nAccuracy:")
# print(accuracy_score(y_test, predictions))

# print("\nClassification Report:")
# print(classification_report(y_test, predictions))


# accuracy 77.53% using balanced logistic regression----

import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import classification_report, accuracy_score

# Load Dataset
df = pd.read_csv("mental_heath_unbanlanced.csv")

# Encode Labels
le = LabelEncoder()
df["label"] = le.fit_transform(df["status"])

# Features and Labels
X = df["text"]
y = df["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Convert Text to Numbers
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)
model =LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nTF-IDF completed!")

# Train Model

model.fit(X_train_vec, y_train)

# Save Model
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save TF-IDF Vectorizer
with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Save Label Encoder
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("\nModel saved successfully!")


print("\nModel Training Completed!")

# Predictions
predictions = model.predict(X_test_vec)

# Evaluation
print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

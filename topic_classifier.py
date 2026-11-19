# Assignment 4 - Part 1
# AG News Text Classification
# Using CountVectorizer, TF-IDF, and MLP

# Import the libraries we need
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# The four news categories
CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]

SEED = 42
MAX_FEATURES = 20000  # Use up to 20,000 words when training

# Step 1: Load the AG News dataset
# Try loading the dataset using torchtext first
try:
   from torchtext.datasets import AG_NEWS

   train_data = list(AG_NEWS(split="train"))
   test_data = list(AG_NEWS(split="test"))

   # Separate the article text and labels
   # Subtract 1 because torchtext labels start at 1
   y_train = np.array([label - 1 for label, text in train_data])
   y_test = np.array([label - 1 for label, text in test_data])

   train_texts = [text for label, text in train_data]
   test_texts = [text for label, text in test_data]

except Exception:
   # Use Hugging Face if torchtext does not work
   print("Using Hugging Face dataset instead")

   from datasets import load_dataset
   data = load_dataset("fancyzhx/ag_news")

   # Get the training and testing articles and labels
   train_texts = list(data["train"]["text"])
   test_texts = list(data["test"]["text"])

   y_train = np.array(data["train"]["label"])
   y_test = np.array(data["test"]["label"])

# The article text already includes the title and description
print("Training articles:", len(train_texts))
print("Testing articles:", len(test_texts))

# Step 2: Look at the dataset
# Show one article from each news category
print("\nExample article from each category:")

for number, name in enumerate(CATEGORIES):
   for i in range(len(train_texts)):
       if y_train[i] == number:
           print("\nCategory:", name)
           print("Article:", train_texts[i][:200])
           break

# Count how many articles belong to each category
counts = pd.DataFrame({
   "Train": np.bincount(y_train, minlength=4),
   "Test": np.bincount(y_test, minlength=4)
}, index=CATEGORIES)

print("\nNumber of articles per category:")
print(counts)

# Step 3: Convert text into numbers
# CountVectorizer counts how many times words appear
count_full = CountVectorizer()

# Learn the words from training articles
dtm_train = count_full.fit_transform(train_texts)

# Use the same words for testing articles
dtm_test = count_full.transform(test_texts)

# TF-IDF gives words weights based on their importance
tfidf_full = TfidfVectorizer()

tfidf_train = tfidf_full.fit_transform(train_texts)
tfidf_test = tfidf_full.transform(test_texts)

# Calculate sparsity of the document-term matrix
# Sparsity tells us how many cells contain zero
total_cells = dtm_train.shape[0] * dtm_train.shape[1]
nonzero_cells = dtm_train.nnz
sparsity = (1 - nonzero_cells / total_cells) * 100

print("\nTraining DTM shape:", dtm_train.shape)
print("Non-zero cells:", nonzero_cells)
print("Sparsity:", round(sparsity, 4), "%")
print("Training TF-IDF shape:", tfidf_train.shape)

# Step 4: Train and test the MLP model
# This function trains a model and checks how well it works
def train_and_evaluate(name, vectorizer):

   print("\nTraining:", name)

   # Convert articles into numerical features
   X_train = vectorizer.fit_transform(train_texts)
   X_test = vectorizer.transform(test_texts)

   # Create the MLP neural network
   # Use the same settings for all four models
   mlp = MLPClassifier(
       hidden_layer_sizes=(128,),  # One hidden layer with 128 neurons
       activation="relu",          # Activation function
       solver="adam",              # Optimizer
       learning_rate_init=0.001,   # Learning rate
       batch_size=128,             # Number of articles per batch
       max_iter=15,                # Maximum training iterations
       early_stopping=True,        # Stop if validation stops improving
       validation_fraction=0.1,    # Use 10% of training data for validation
       n_iter_no_change=2,         # Stop after 2 rounds without improvement
       random_state=SEED
   )

   # Start timing the training
   start = time.time()
   # Train the model
   mlp.fit(X_train, y_train)
   # Predict categories for the test articles
   y_pred = mlp.predict(X_test)

   # Calculate accuracy and precision
   accuracy = accuracy_score(y_test, y_pred)
   precision = precision_score(y_test, y_pred, average="macro")

   # Save the results
   result = {
       "name": name,
       "vectorizer": vectorizer,
       "mlp": mlp,
       "y_pred": y_pred,
       "accuracy": accuracy,
       "macro_precision": precision,
       "val_score": mlp.best_validation_score_,
       "epochs": mlp.n_iter_,
       "seconds": time.time() - start
   }

   print("Epochs:", mlp.n_iter_)
   print("Accuracy:", round(accuracy, 4))
   print("Macro Precision:", round(precision, 4))
   print("Time:", round(result["seconds"], 2), "seconds")

   return result

# Step 5: Compare four configurations
# Compare CountVectorizer and TF-IDF
# Each one is tested with and without stop words
configs = [
   ("CountVectorizer, no stop-word removal",
    CountVectorizer(max_features=MAX_FEATURES)),

   ("TfidfVectorizer, no stop-word removal",
    TfidfVectorizer(max_features=MAX_FEATURES)),

   ("CountVectorizer, stop-word removal",
    CountVectorizer(max_features=MAX_FEATURES, stop_words="english")),

   ("TfidfVectorizer, stop-word removal",
    TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english"))
]

# Train each model and store its results
results = []

for name, vectorizer in configs:
   result = train_and_evaluate(name, vectorizer)
   results.append(result)

# Step 6: Evaluate the CountVectorizer MLP
# The first model uses CountVectorizer without removing stop words
first = results[0]


print("\nITEM 2: MLP Results")


# Print the model settings
print("Input features:", MAX_FEATURES)
print("Hidden layers: 1")
print("Neurons: 128")
print("Activation: ReLU")
print("Optimizer: Adam")
print("Loss function: Cross-entropy")
print("Learning rate: 0.001")
print("Batch size: 128")
print("Maximum epochs: 15")
print("Epochs completed:", first["epochs"])


print("\nTest Accuracy:", round(first["accuracy"], 4))
print("Macro Precision:", round(first["macro_precision"], 4))

# Create the confusion matrix
# Rows are actual categories and columns are predictions
matrix = confusion_matrix(y_test, first["y_pred"])
matrix_table = pd.DataFrame(
   matrix,
   index=CATEGORIES,
   columns=CATEGORIES
)

print("\nConfusion Matrix:")
print(matrix_table)

# Find three articles that were classified incorrectly
wrong = np.where(first["y_pred"] != y_test)[0]

# Choose three random mistakes
picked = np.random.RandomState(SEED).choice(wrong, 3, replace=False)

print("\nThree Misclassified Articles:")

for i in picked:
   print("\nTrue Category:", CATEGORIES[y_test[i]])
   print("Predicted Category:", CATEGORIES[first["y_pred"][i]])
   print("Article:", test_texts[i][:300])

# Step 7: Show the comparison results
# Put all four model results into one table
summary = pd.DataFrame({
   "Configuration": [r["name"] for r in results],
   "Test Accuracy": [round(r["accuracy"], 4) for r in results],
   "Macro Precision": [round(r["macro_precision"], 4) for r in results],
   "Validation Score": [round(r["val_score"], 4) for r in results]
})
print("\nITEM 3: Model Comparison")
print(summary.to_string(index=False))

# Choose the best model using validation accuracy
# We do not use test accuracy to choose the model
best = max(results, key=lambda r: r["val_score"])

print("\nBest Model:", best["name"])

# Show the confusion matrix for the selected model
best_matrix = confusion_matrix(y_test, best["y_pred"])

best_matrix_table = pd.DataFrame(
   best_matrix,
   index=CATEGORIES,
   columns=CATEGORIES
)

print("\nBest Model Confusion Matrix:")
print(best_matrix_table)

# Step 8: Save the results
# Create a folder for the saved files
os.makedirs("artifacts", exist_ok=True)

# Save the best model so we can use it in Part 2
joblib.dump({
   "name": best["name"],
   "vectorizer": best["vectorizer"],
   "mlp": best["mlp"]
}, "artifacts/best_model.joblib")

# Save the comparison table as a CSV file
summary.to_csv("artifacts/part1_summary.csv", index=False)
print("\nModel and results saved successfully!")
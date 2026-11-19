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
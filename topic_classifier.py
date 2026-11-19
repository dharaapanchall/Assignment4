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

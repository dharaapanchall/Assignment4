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
# Spam Text Classifier

A machine learning project that classifies SMS messages as spam or ham (legitimate) using various classification algorithms including Naive Bayes, Decision Trees, and text preprocessing techniques.

## Dataset

- Dataset source: (https://www.kaggle.com/datasets/team-ai/spam-text-message-classification)
After changing the name of the dataset, the project uses the `spammsg.csv` dataset containing 5,572 SMS messages with the following structure:
- Category: Label indicating whether the message is 'spam' or 'ham'
- Message: The actual SMS text content

### Dataset Statistics
- Total messages: 5,157 (after removing duplicates)
- Ham messages: 4,516 (87.6%)
- Spam messages: 641 (12.4%)
- Average message length: 52 characters, 9 words
- Ham messages average: 44 characters
- Spam messages average: 104 characters

## Features

- Data Preprocessing: Text cleaning, punctuation removal, stopword filtering
- Multiple Algorithms: Multinomial Naive Bayes, Complement Naive Bayes, Decision Tree
- Text Vectorization: Count Vectorizer for feature extraction
- Model Evaluation: Comprehensive metrics including accuracy, precision, recall, F1-score
- Visualization: Confusion matrices, ROC curves, precision-recall curves
- Feature Analysis: Top spam words identification

## Installation

### Prerequisites
Make sure you have Python 3.7+ installed on your system.

### Required Libraries
```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk
```

### NLTK Data Setup
After installing NLTK, download the required data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Model Performance

The Multinomial Naive Bayes classifier achieved the best overall performance with 97% test accuracy.
MNB is especially effective for text classification tasks because it works well with word frequency features, making it a natural fit for spam vs. ham message classification.

## Usage

### Running the Notebook
1. Clone this repository
2. Ensure `spammsg.csv` is in the same directory as `textmodel.ipynb`
3. Open and run `textmodel.ipynb` in Jupyter Notebook or JupyterLab

### Predicting New Messages
I've provided a cell in Jupyter where you can input the text you'd like to classify by adding it to new_text = []. Once you run the cell, you'll see the predicted category.
I wanted to keep it simple, just to demonstrate the functionality—without creating a complex input interface.

```python
# Example usage for new message classification
new_text = ["Exclusive deal just for you! Get unlimited data for only $5 a month."]
new_text_vectorized = vectorizer.transform(new_text)
prediction = mnb.predict(new_text_vectorized)
result = encoder.inverse_transform(prediction)
print(result)  # Output: ['spam']
```

## Project Structure

```
spam-text-classifier/
├── spammsg.csv          # Dataset file
├── textmodel.ipynb      # Main Jupyter notebook
└── README.md           # Project documentation
```

## Methodology

### 1. Data Preprocessing
- Text Cleaning: Convert to lowercase, remove punctuation
- Stopword Removal: Filter out common English stopwords
- Tokenization: Split text into individual words
- Duplicate Removal: Remove duplicate messages from dataset

### 2. Feature Engineering
- Count Vectorization: Convert text to numerical features
- Label Encoding: Transform categorical labels to numerical format

### 3. Model Training & Evaluation
- Train-Test Split: 75-25 split with stratification
- Multiple Classifiers: Compare Naive Bayes variants and Decision Tree
- Cross-validation: Ensure robust model performance
- Comprehensive Metrics: Accuracy, precision, recall, F1-score, ROC-AUC

### 4. Model Analysis
- Confusion Matrix: Visualize classification performance
- Feature Importance: Identify top spam indicator words
- ROC & Precision-Recall Curves: Evaluate model discrimination ability

## Key Insights

- Spam messages are typically longer than ham messages (104 vs 44 characters)
- Multinomial Naive Bayes performs best for this text classification task
- High precision (84%) minimizes false positives (legitimate messages marked as spam)
- High recall (93%) effectively catches most spam messages
- The model identifies characteristic spam words for feature importance analysis

## Contributing

Feel free to fork this project and submit pull requests for any improvements:
- Additional preprocessing techniques
- New classification algorithms
- Enhanced visualization
- Performance optimizations

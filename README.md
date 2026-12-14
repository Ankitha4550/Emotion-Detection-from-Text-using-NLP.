# Emotion Detection from Text using NLP

A machine learning project that classifies the emotion expressed in a piece of English text. It covers text preprocessing, feature extraction and a comparison of three models.

## Dataset

The notebook reads `emotion train.txt`, a semicolon-separated file with 16,000 rows and two columns: `text` and `emotion`. The data has six emotion classes: sadness, anger, love, surprise, fear and joy. There are no missing values.

## Workflow

1. **Label encoding:** each emotion is mapped to a number.
2. **Text cleaning:** lowercasing, then removal of punctuation, numbers and non-ASCII characters such as emojis.
3. **Stopword removal:** text is tokenized with NLTK and English stopwords are removed.
4. **Train-test split:** 80% training and 20% testing (`random_state=42`).
5. **Feature extraction:** Bag of Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`).
6. **Modelling:** Multinomial Naive Bayes and Logistic Regression.

## Results

| Model | Features | Test accuracy |
|---|---|---|
| Logistic Regression | TF-IDF | **86.16%** |
| Multinomial Naive Bayes | Bag of Words | 76.78% |
| Multinomial Naive Bayes | TF-IDF | 66.09% |

Logistic Regression with TF-IDF features performed best.

## Tech Stack

Python, NumPy, Pandas, NLTK, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## How to Run

1. Clone this repository.
2. Install the dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn nltk scikit-learn notebook
   ```
3. Place `emotion train.txt` in the same folder as the notebook.
4. Open the notebook:
   ```bash
   jupyter notebook emotion_project.ipynb
   ```
5. Run all cells. If NLTK reports that `punkt_tab` is missing, run `nltk.download('punkt_tab')`.

## Future Improvements

- Keep negation words such as "not" during stopword removal, since they can change the emotion of a sentence.
- Evaluate with precision, recall, F1-score and a confusion matrix.
- Save the best model and vectorizer, and add a function to predict the emotion of new text.

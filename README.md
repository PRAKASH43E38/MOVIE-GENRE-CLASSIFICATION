# 🎬 Movie Genre Classification using NLP & Machine Learning

> Predict movie genres from plot summaries using TF-IDF vectorization and Logistic Regression — a clean, production-style NLP pipeline built as part of the CodSoft Machine Learning Internship (Task 1).

---

## 📌 Problem Statement

Given a movie's **title** and **plot summary**, predict its **genre** (e.g., Drama, Comedy, Action, Thriller) using classical NLP and machine learning techniques.

This is a **multi-class text classification** problem where the input is raw natural language and the output is one of ~27 genre categories.

---

## 🗂️ Dataset

| File | Description |
|---|---|
| `train_data.txt` | Labeled training data — ID, Title, Genre, Description |
| `test_data.txt` | Unlabeled test data — ID, Title, Description |
| `test_data_solution.txt` | Ground truth labels for test data (evaluation) |
| `description.txt` | Dataset metadata |

**Format:** Each line is `ID ::: Title ::: Genre ::: Plot Description`

---

## 🏗️ Project Pipeline

```
Raw Text (.txt)
     │
     ▼
Data Loading & Parsing
     │
     ▼
Text Preprocessing
  - Lowercase
  - Remove special characters & punctuation
  - Combine title + description
     │
     ▼
TF-IDF Vectorization
  - Unigrams + Bigrams (1,2)
  - min_df=2, max_df=0.85
  - English stop words removed
     │
     ▼
Logistic Regression Classifier
  - solver: liblinear
  - class_weight: balanced
  - max_iter: 1000
     │
     ▼
Stratified 5-Fold Cross Validation
     │
     ▼
Final Model Training + Evaluation
     │
     ▼
Predictions → test_predictions.csv
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Handling | pandas |
| NLP / Features | scikit-learn TfidfVectorizer |
| Model | scikit-learn LogisticRegression |
| Evaluation | accuracy_score, classification_report, cross_val_score |
| Pipeline | sklearn.pipeline.Pipeline |

---

## 📊 Model Details

### TF-IDF Configuration
- `ngram_range=(1, 2)` — captures both single words and two-word phrases
- `min_df=2` — ignores extremely rare terms (noise reduction)
- `max_df=0.85` — ignores overly common terms (genre-agnostic words)
- `stop_words='english'` — removes filler words

### Logistic Regression Configuration
- `solver='liblinear'` — efficient for high-dimensional sparse text data
- `class_weight='balanced'` — handles genre imbalance in dataset
- `random_state=42` — reproducibility

### Validation Strategy
- **Stratified 5-Fold Cross-Validation** — maintains genre distribution across folds
- Prevents data leakage and gives reliable accuracy estimate

---

## 📁 Project Structure

```
movie-genre-classification/
│
├── movie_genre_classifier.ipynb   # Main notebook (full pipeline)
├── train_data.txt                 # Training data
├── test_data.txt                  # Test data (unlabeled)
├── test_data_solution.txt         # Test data ground truth
├── description.txt                # Dataset description
├── test_predictions.csv           # Model output predictions
└── README.md
```

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/PRAKASH43E38/movie-genre-classification.git
cd movie-genre-classification
```

**2. Install dependencies**
```bash
pip install pandas scikit-learn
```

**3. Place dataset files** in the same directory as the notebook

**4. Run the notebook**
```bash
jupyter notebook movie_genre_classifier.ipynb
```

Cells run top-to-bottom — cross-validation → training → evaluation → prediction export.

---

## 🔍 Feature Inspection

The notebook includes a feature inspection step that shows **top 10 TF-IDF words** for each genre from the trained classifier's coefficients. Example:

```
drama     : life, family, young, love, man, story, woman, time, ...
comedy    : wedding, friends, falls, love, hilarious, group, ...
thriller  : killer, detective, murder, crime, police, agent, ...
horror    : haunted, evil, supernatural, cursed, ghost, ...
```

This helps verify that the model learned **genuinely genre-relevant patterns**, not noise.

---

## 📈 Results

| Metric | Value |
|---|---|
| CV Accuracy (5-fold mean) | *Run notebook to see* |
| CV Std Dev | *Run notebook to see* |
| Test Accuracy | *Run notebook to see* |

> **Note:** Fill in your actual values after running the notebook.

---

## 💡 Key Design Decisions

| Decision | Reason |
|---|---|
| Title + Description combined | Title alone is too short; description alone misses genre signals in the title |
| Bigrams included | Phrases like "serial killer", "romantic comedy" are genre-specific |
| `class_weight='balanced'` | Genre distribution is skewed (Drama >> Western); balancing prevents bias |
| `liblinear` solver | Fastest and most memory-efficient for sparse high-dim TF-IDF matrices |
| Stratified K-Fold | Ensures rare genres are represented in every fold |

---

## 🔮 Potential Improvements

- Add Naive Bayes and LinearSVC for comparison
- Hyperparameter tuning with GridSearchCV
- Try word embeddings (Word2Vec, GloVe) instead of TF-IDF
- Handle multi-label genres (a movie can be both Drama and Romance)
- Deploy as a Flask/FastAPI web app

---

## 🏷️ Tags

`machine-learning` `nlp` `text-classification` `tfidf` `logistic-regression` `scikit-learn` `movie-genres` `codsoft-internship` `python`

---

## 👤 Author

**Prakash S**
B.Tech AI & Data Science | Saranathan College of Engineering, Trichy
- GitHub: [@PRAKASH43E38](https://github.com/PRAKASH43E38)
- LinkedIn: [sprakax-r-349288356](https://linkedin.com/in/sprakax-r-349288356)

*Built as Task 1 of the CodSoft Machine Learning Internship — June/July 2026*

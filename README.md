# Fake News Detection

A text classifier that labels news articles as **REAL** or **FAKE** using TF-IDF features and a **Passive Aggressive Classifier**, reaching **95.1% accuracy** on a held-out test set. It also shows why PAC is a good fit for news: it can keep learning from a stream of articles in mini-batches without retraining from scratch.

## Results

Dataset: 6,270 unique articles (balanced REAL/FAKE). 80/20 stratified split, plus 5-fold cross-validation on the training part. From `reports/results.csv`:

| Model | 5-fold CV accuracy | Test accuracy | Recall on FAKE | Macro F1 |
|---|---|---|---|---|
| **Passive Aggressive** | **0.950 ± 0.005** | 0.951 | 0.950 | 0.951 |
| Linear SVM | 0.946 ± 0.008 | 0.952 | 0.952 | 0.952 |
| Logistic Regression | 0.942 ± 0.006 | 0.948 | 0.950 | 0.948 |
| Multinomial NB | 0.930 ± 0.004 | 0.931 | 0.902 | 0.931 |

PAC and Linear SVM are effectively tied on accuracy. PAC wins on the cross-validation mean and, more importantly, supports `partial_fit`, so it can learn online.

**Online learning** (`python -m fake_news.stream`): the classifier sees articles in batches of 500 with a hashing vectoriser, and holdout accuracy climbs from 87% to 94% with no full retrain.

![](reports/figures/online_learning.png)

| Confusion matrix | Strongest signals per class |
|---|---|
| ![](reports/figures/confusion_pac.png) | ![](reports/figures/top_terms.png) |

## How it works

1. **Data** (`data.py`): headline + body joined into one document, whitespace normalised, duplicates dropped.
2. **Features**: TF-IDF over unigrams and bigrams, English stop words removed, terms in more than 70% of articles dropped (`max_df=0.7`), sublinear TF.
3. **Model** (`models.py`): Passive Aggressive Classifier (PA-I, hinge loss, C=0.5). It stays "passive" when a prediction is correct with enough margin and makes an "aggressive" update when it is wrong. That makes it fast on large, sparse text data.
4. **Evaluation** (`train.py`): stratified K-fold CV, accuracy, precision, recall, F1, confusion matrix, and the most indicative n-grams read straight from the model weights.
5. **Streaming** (`stream.py`): `HashingVectorizer` + `partial_fit` to simulate articles arriving over time.

Note on scikit-learn versions: `PassiveAggressiveClassifier` was deprecated in scikit-learn 1.8 in favour of the equivalent `SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1")`. The code uses whichever your version provides.

## Run it

```bash
git clone https://github.com/sharmashubham99/fake-news-detection.git
cd fake-news-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m fake_news.train          # ~1 minute, saves models/pac_tfidf.joblib
python -m fake_news.stream         # online-learning demo
python -m fake_news.predict --title "Headline here" --text "Article body here"
streamlit run app.py               # paste any article, see the prediction and the words behind it
pytest
```

## Limitations

The model learns the writing patterns of one dataset, not the truth of a claim. The top FAKE features include dates like "october 2016" and words like "share" and "advertisement", which are artefacts of how the fake articles were scraped. Expect lower accuracy on news from other years or topics. A real deployment would need fresher data, source metadata and a human in the loop.

## Data

`data/news.csv.gz`: the widely used "fake_or_real_news" dataset (6,335 articles from the 2016 US election period) compiled by George McIntire. Compressed to keep the repo small; pandas reads it directly.

## Licence

MIT

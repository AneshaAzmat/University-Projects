# airline_nlp_pipeline.py
# NLTK + spaCy + Hugging Face NLP pipeline for Twitter US Airline Sentiment

import os
import re
import time
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import spacy

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag
from transformers import pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")

# ---------------- SETTINGS ----------------
DATA_FILE = "Tweets.csv"
OUTPUT_DIR = "airline_nlp_outputs"
SAMPLE_SIZE = 10           # Same 10 tweets are compared by all three libraries
HF_ROWS = 500              # Set to None to run Hugging Face on every tweet
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- DOWNLOAD NLTK DATA ----------------
for package in [
    "punkt", "punkt_tab", "stopwords", "wordnet",
    "omw-1.4", "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng"
]:
    nltk.download(package, quiet=True)

# ---------------- LOAD DATA ----------------
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        "Tweets.csv not found. Put it in the same folder as this Python file."
    )

df = pd.read_csv(DATA_FILE)
print("\nDATASET SHAPE:", df.shape)
print("\nCOLUMNS:\n", df.columns.tolist())

required = ["text", "airline_sentiment"]
if not set(required).issubset(df.columns):
    raise ValueError("CSV must contain 'text' and 'airline_sentiment' columns.")

df = df.dropna(subset=required).copy()
df["text"] = df["text"].astype(str)
df["airline_sentiment"] = df["airline_sentiment"].str.lower().str.strip()
df = df[df["airline_sentiment"].isin(["negative", "neutral", "positive"])].reset_index(drop=True)

print("\nSENTIMENT COUNTS:\n", df["airline_sentiment"].value_counts())
print("\nDATASET INFO:")
print(df[["text", "airline_sentiment"]].head())

# ---------------- DATASET INVESTIGATION / GRAPHS ----------------
df["tweet_length"] = df["text"].apply(lambda x: len(x.split()))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(data=df, x="airline_sentiment",
              order=["negative", "neutral", "positive"], ax=axes[0])
axes[0].set_title("Airline Tweet Sentiment Distribution")
axes[0].set_xlabel("Sentiment")

sns.histplot(df["tweet_length"], bins=30, ax=axes[1])
axes[1].set_title("Tweet Length Distribution")
axes[1].set_xlabel("Number of words")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dataset_analysis.png"), dpi=150)
plt.show()

# ---------------- NLTK PREPROCESSING ----------------
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def nltk_process(text):
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    filtered = [word for word in tokens if word not in stop_words]
    stems = [stemmer.stem(word) for word in filtered]
    lemmas = [lemmatizer.lemmatize(word) for word in filtered]
    tagged = pos_tag(filtered)

    return {
        "cleaned_text": cleaned,
        "tokens": " ".join(tokens),
        "without_stopwords": " ".join(filtered),
        "stems": " ".join(stems),
        "lemmas": " ".join(lemmas),
        "nltk_pos_tags": str(tagged)
    }

print("\nRunning NLTK preprocessing on all tweets...")
nltk_start = time.time()
nltk_results = df["text"].apply(nltk_process).apply(pd.Series)
nltk_time = time.time() - nltk_start
df = pd.concat([df, nltk_results], axis=1)

# ---------------- SPACY POS + NER ----------------
print("\nLoading spaCy English model...")
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise SystemExit(
        "spaCy English model missing. Run:\n"
        "python -m spacy download en_core_web_sm\n"
        "Then run this file again."
    )

print("Running spaCy POS tagging and NER...")
spacy_start = time.time()
spacy_pos = []
spacy_entities = []

for doc in nlp.pipe(df["text"].tolist(), batch_size=64):
    pos_values = [token.text + "/" + token.pos_ for token in doc if not token.is_space]
    entities = [ent.text + " (" + ent.label_ + ")" for ent in doc.ents]
    spacy_pos.append("; ".join(pos_values))
    spacy_entities.append("; ".join(entities))

spacy_time = time.time() - spacy_start
df["spacy_pos_tags"] = spacy_pos
df["spacy_entities"] = spacy_entities

# ---------------- HUGGING FACE SENTIMENT PIPELINE ----------------
print("\nLoading Hugging Face Twitter sentiment model...")
hf_start = time.time()
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=-1
)
hf_load_time = time.time() - hf_start

# Predict on a manageable subset by default. Set HF_ROWS=None for all tweets.
hf_df = df.copy() if HF_ROWS is None else df.head(HF_ROWS).copy()

print("\nRunning Hugging Face sentiment analysis on", len(hf_df), "tweets...")
hf_start = time.time()
hf_predictions = sentiment_model(
    hf_df["text"].tolist(),
    batch_size=16,
    truncation=True,
    max_length=128
)
hf_time = time.time() - hf_start

hf_df["hf_sentiment"] = [p["label"].lower() for p in hf_predictions]
hf_df["hf_confidence"] = [round(float(p["score"]), 4) for p in hf_predictions]

# ---------------- COMPARE SAME SAMPLE TWEETS ----------------
sample = df.head(SAMPLE_SIZE).copy()
sample["hf_sentiment"] = hf_df.loc[sample.index, "hf_sentiment"].values
sample["hf_confidence"] = hf_df.loc[sample.index, "hf_confidence"].values

sample_columns = [
    "text", "airline_sentiment", "cleaned_text", "tokens",
    "without_stopwords", "stems", "lemmas",
    "nltk_pos_tags", "spacy_pos_tags", "spacy_entities",
    "hf_sentiment", "hf_confidence"
]
sample[sample_columns].to_csv(
    os.path.join(OUTPUT_DIR, "same_tweets_library_comparison.csv"),
    index=False
)

# ---------------- HUGGING FACE EVALUATION ----------------
print("\nHUGGING FACE RESULTS (evaluated subset)")
print("Rows evaluated:", len(hf_df))
print("Accuracy:", round(accuracy_score(
    hf_df["airline_sentiment"], hf_df["hf_sentiment"]
), 4))
print(classification_report(
    hf_df["airline_sentiment"], hf_df["hf_sentiment"],
    labels=["negative", "neutral", "positive"],
    zero_division=0
))

cm = confusion_matrix(
    hf_df["airline_sentiment"], hf_df["hf_sentiment"],
    labels=["negative", "neutral", "positive"]
)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative", "Neutral", "Positive"],
            yticklabels=["Negative", "Neutral", "Positive"])
plt.title("Hugging Face Sentiment Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "hf_confusion_matrix.png"), dpi=150)
plt.show()

# ---------------- SAVE OUTPUTS AND TIMINGS ----------------
df.to_csv(os.path.join(OUTPUT_DIR, "all_nlp_processed_tweets.csv"), index=False)
hf_df.to_csv(os.path.join(OUTPUT_DIR, "huggingface_sentiment_results.csv"), index=False)

timing = pd.DataFrame([
    ["NLTK preprocessing (all tweets)", nltk_time],
    ["spaCy POS + NER (all tweets)", spacy_time],
    ["Hugging Face model loading", hf_load_time],
    ["Hugging Face inference (" + str(len(hf_df)) + " tweets)", hf_time]
], columns=["Stage", "Time_seconds"])
timing.to_csv(os.path.join(OUTPUT_DIR, "library_timings.csv"), index=False)

print("\nTIMINGS:\n", timing)
print("\nSAMPLE COMPARISON:\n",
      sample[["text", "airline_sentiment", "spacy_entities",
              "hf_sentiment", "hf_confidence"]].to_string(index=False))

print("\nDONE! All files saved in:", OUTPUT_DIR)

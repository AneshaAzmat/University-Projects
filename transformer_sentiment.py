
import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from torch.utils.data import Dataset
import torch

# 1. LOAD DATASET
df = pd.read_csv("amazon_reviews.csv")
df = df.dropna(subset=["content", "label"])
df["title"] = df["title"].fillna("")
df["text"] = df["title"] + " " + df["content"].astype(str)

print("Dataset:", df.shape)
print(df["label"].value_counts())

# 2. DATA ANALYSIS
df["length"] = df["text"].apply(lambda x: len(x.split()))

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
sns.countplot(x=df["label"])
plt.title("Positive and Negative Reviews")

plt.subplot(1,2,2)
sns.histplot(df["length"], bins=30)
plt.title("Review Length Distribution")
plt.tight_layout()
plt.show()

# 3. SPLIT DATA
X_train, X_temp, y_train, y_temp = train_test_split(
    df["text"], df["label"], test_size=0.30,
    random_state=42, stratify=df["label"])

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp)

results = []

# 4. TF-IDF + LOGISTIC REGRESSION
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

start = time.time()
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
lr_train = time.time() - start

start = time.time()
pred = lr.predict(X_test_tfidf)
lr_test = time.time() - start

def evaluate(name, actual, predicted, train_time, test_time):
    acc = accuracy_score(actual, predicted)
    pre = precision_score(actual, predicted)
    rec = recall_score(actual, predicted)
    f1 = f1_score(actual, predicted)

    results.append([name, acc, pre, rec, f1, train_time, test_time])

    print("\n", name)
    print(classification_report(actual, predicted))

    cm = confusion_matrix(actual, predicted)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.show()

evaluate("TF-IDF Logistic Regression", y_test, pred,
         lr_train, lr_test)

# 5. TRANSFORMER DATASET
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        item = self.tokenizer(
            str(self.texts[index]),
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )
        item = {k:v.squeeze(0) for k,v in item.items()}
        item["labels"] = torch.tensor(int(self.labels[index]))
        return item

# 6. TRAIN DISTILBERT AND BERT
def train_transformer(model_name):

    print("\nTraining:", model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2)

    train_data = ReviewDataset(X_train, y_train, tokenizer)
    val_data = ReviewDataset(X_val, y_val, tokenizer)
    test_data = ReviewDataset(X_test, y_test, tokenizer)

    args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=2e-5,
        evaluation_strategy="epoch",
        save_strategy="no",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=val_data
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start

    start = time.time()
    output = trainer.predict(test_data)
    test_time = time.time() - start

    predictions = np.argmax(output.predictions, axis=1)

    evaluate(model_name, y_test, predictions,
             train_time, test_time)

    save_path = "./saved_" + model_name.split("-")[0]
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)

# 7. RUN BOTH TRANSFORMERS
train_transformer("distilbert-base-uncased")
train_transformer("bert-base-uncased")

# 8. SAVE COMPARISON TABLE
comparison = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall",
    "F1 Score", "Training Time", "Inference Time"
])

os.makedirs("outputs", exist_ok=True)
comparison.to_csv("outputs/model_comparison.csv", index=False)

print("\nFINAL MODEL COMPARISON")
print(comparison)

# 9. SAVE GRAPH
comparison.set_index("Model")[[
    "Accuracy", "Precision", "Recall", "F1 Score"
]].plot(kind="bar", figsize=(10,5))

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.show()

print("\nPROJECT COMPLETED!")

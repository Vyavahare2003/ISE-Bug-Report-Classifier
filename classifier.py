import os
import time
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from scipy import stats

def load_and_preprocess_data(sample_size=10000):
    print(f"Loading data from HuggingFace dataset (sampling {sample_size} records)...")
    dataset = load_dataset('AliArshad/Bugzilla_Eclipse_Bug_Reports_Dataset', split='train')
    df = dataset.to_pandas()
    
    # Clean data: drop rows with missing descriptions or severity
    df = df.dropna(subset=['Short Description', 'Severity Label'])
    
    # We will sample the data to make the experiment run faster for coursework demonstration
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    X = df['Short Description'].values
    y = df['Severity Label'].values
    return X, y

def build_and_evaluate_models(X, y):
    print("\n--- Preprocessing Text with TF-IDF ---")
    start = time.time()
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_tfidf = vectorizer.fit_transform(X)
    print(f"TF-IDF Vectorization took {time.time() - start:.2f}s")
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
    
    print("\n=== Baseline Model: Naive Bayes ===")
    nb_model = MultinomialNB()
    start = time.time()
    nb_model.fit(X_train, y_train)
    print(f"Training took {time.time() - start:.2f}s")
    
    nb_preds = nb_model.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_preds)
    print("Baseline (Naive Bayes) Accuracy:", nb_acc)
    print(classification_report(y_test, nb_preds, zero_division=0))
    
    print("\n=== Proposed Tool: Support Vector Machine (LinearSVC) ===")
    svm_model = LinearSVC(random_state=42, max_iter=2000)
    start = time.time()
    svm_model.fit(X_train, y_train)
    print(f"Training took {time.time() - start:.2f}s")
    
    svm_preds = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    print("Proposed (SVM) Accuracy:", svm_acc)
    print(classification_report(y_test, svm_preds, zero_division=0))
    
    print("\n=== Statistical Testing (K-Fold Cross Validation) ===")
    # 5-fold cross validation for statistical comparison
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    print("Running Cross Validation for Naive Bayes...")
    nb_cv_scores = cross_val_score(MultinomialNB(), X_tfidf, y, cv=kf, scoring='accuracy')
    
    print("Running Cross Validation for SVM...")
    svm_cv_scores = cross_val_score(LinearSVC(random_state=42, max_iter=2000), X_tfidf, y, cv=kf, scoring='accuracy')
    
    print("\n--- 5-Fold Accuracy Scores ---")
    print(f"Naive Bayes CV Accuracies: {nb_cv_scores}")
    print(f"SVM CV Accuracies:         {svm_cv_scores}")
    print(f"Average NB: {np.mean(nb_cv_scores):.4f} | Average SVM: {np.mean(svm_cv_scores):.4f}")
    
    # Wilcoxon signed-rank test
    stat, p_value = stats.wilcoxon(nb_cv_scores, svm_cv_scores)
    print(f"\nWilcoxon signed-rank test p-value: {p_value:.4f}")
    if p_value < 0.05:
        print("Conclusion: The difference between SVM and Naive Bayes is statistically significant (p < 0.05).")
    else:
        print("Conclusion: The difference between SVM and Naive Bayes is NOT statistically significant (p >= 0.05).")

if __name__ == '__main__':
    X, y = load_and_preprocess_data(sample_size=30000)
    build_and_evaluate_models(X, y)

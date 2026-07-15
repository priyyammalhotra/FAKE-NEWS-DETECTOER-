

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from scipy.sparse import hstack

import joblib


def run_classification():
    print("TruthLens AI - Starting Classification Model Training...")

    
    try:
        df = pd.read_csv("truthlens_features.csv")
    except FileNotFoundError:
        print("Error: truthlens_features.csv not found. Run Data Prep first!")
        return

    
    df = df.dropna(subset=['cleaned_text', 'label'])

    
    
    
    
    
    
    
    y = df['label'].astype(int)

    
    print("\n1. Vectorizing text with TF-IDF (max 5000 features)...")
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
    x_text_sparse = tfidf_vectorizer.fit_transform(df['cleaned_text'])

    
    print("2. Fusing NLP Linguistic Features with TF-IDF matrix...")
    linguistic_features = df[['entity_density', 'sentiment_neg', 'sentiment_pos', 'sentiment_compound', 'adj_adv_density']].values

    x_combined = hstack([x_text_sparse, linguistic_features])

    
    x_train, x_test, y_train, y_test = train_test_split(x_combined, y, test_size=0.2, random_state=42, stratify=y)

    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)
    }

    
    print("\n3. Training and Evaluating Models...")
    results = {}
    best_f1 = 0
    best_model_name = ""
    best_model = None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        
        
        y_prob = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')

        try:
            roc = roc_auc_score(y_test, y_prob)
        except ValueError:
            roc = 0.0 

        print(f"--- {name} Results ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc:.4f}")
        print("\nPer-Class Breakdown (0=Fake, 1=Real):")
        print(classification_report(y_test, y_pred, target_names=["Fake News", "Real News"]))

        results[name] = {"model": model, "f1": f1}

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    print("\n========================================================")
    print(f"Best Model: {best_model_name} (F1-Score: {best_f1:.4f})")
    print("========================================================")

    print("\n4. Saving the best model and vectorizer for Watson Backend...")
    joblib.dump(best_model, "best_truthlens_model.pkl")
    joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.pkl")
    print("Models serialized successfully! Ready for Watson Integration.")

if __name__ == "__main__":
    run_classification()

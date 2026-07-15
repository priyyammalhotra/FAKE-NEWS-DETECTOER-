
import joblib
from scipy.sparse import hstack
from nlp_core import TruthLensPreprocessor


class WatsonTruthLensBackend:
    """
    This acts as the backend/webhook for IBM Watson Assistant.
    Watson will send the user's text here, and this will return a conversational
    explanation of the ML model's prediction.
    """
    def __init__(self):
        print("Loading TruthLens Model and Vectorizer...")
        try:
            self.model = joblib.load("best_truthlens_model.pkl")
            self.vectorizer = joblib.load("tfidf_vectorizer.pkl")
            self.preprocessor = TruthLensPreprocessor()
        except FileNotFoundError:
            print("ERROR: Model files not found. Please run Data Prep and Model Training first.")
            self.model = None

    def predict_and_explain(self, text):
        if not self.model:
            return "Error: Backend model not initialized."

        if len(text.strip()) < 10:
            return "Please provide a longer text or headline for me to analyze."

        
        features = self.preprocessor.extract_linguistic_features(text)
        cleaned_text = features['cleaned_text']

        
        text_vector = self.vectorizer.transform([cleaned_text])

        
        
        nlp_features = [[
            features['entity_density'],
            features['sentiment_neg'],
            features['sentiment_pos'],
            features['sentiment_compound'],
            features['adj_adv_density']
        ]]

        x_combined = hstack([text_vector, nlp_features])

        
        prediction = self.model.predict(x_combined)[0]

        
        
        
        
        
        label = "FAKE" if prediction == 0 else "REAL"

        
        sentiment = features['sentiment_compound']
        density = features['entity_density']

        explanation = f"TruthLens Analysis Complete.\n\nI have flagged this article as **{label}**.\n\n"
        explanation += "Here is the linguistic breakdown explaining my decision:\n"

        
        if abs(sentiment) > 0.5:
            explanation += f"- [!] Sensationalism Marker: The sentiment score is highly extreme ({sentiment}), which is a common tactic in fake news to manipulate emotions (fear/outrage).\n"
        else:
            explanation += f"- [ok] Neutral Tone: The sentiment is relatively neutral ({sentiment}), which aligns with objective journalism.\n"

        
        if density < 0.05:
            explanation += f"- [!] Verifiable Facts Marker: The named entity density is extremely low ({density:.2f}). This text lacks specific people, places, or organizations, making it hard to fact-check (common in fake news).\n"
        else:
            explanation += f"- [ok] Verifiable Facts Marker: The text cites a high density of specific named entities ({density:.2f}), suggesting it is reporting on verifiable events.\n"

        
        modifiers = features['adj_adv_density']
        if modifiers > 0.18:
            explanation += f"- [!] Sensational Language Marker: The adjective/adverb density is high ({modifiers:.2f}). Excessive use of descriptive modifiers is a hallmark of opinion-driven or sensationalized writing.\n"
        else:
            explanation += f"- [ok] Objective Language: The modifier density is low ({modifiers:.2f}), consistent with fact-based, objective reporting.\n"

        return explanation

if __name__ == "__main__":
    print("\n--- TRUTHLENS AI: OFFLINE CHATBOT MODE ---")
    print("This bot runs 100% locally on your machine. No IBM Cloud API keys required!")
    watson_backend = WatsonTruthLensBackend()

    if watson_backend.model:
        print("\nType a news headline or article to test it (or type 'quit' to exit):")
        while True:
            user_input = input("\nYou: ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Exiting TruthLens AI. Goodbye!")
                break

            print("\nTruthLens Bot is thinking...")
            response = watson_backend.predict_and_explain(user_input)
            print(f"\nTruthLens Bot:\n{response}")

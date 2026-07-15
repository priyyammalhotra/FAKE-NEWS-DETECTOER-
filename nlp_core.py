
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import pos_tag, ne_chunk










class TruthLensPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.sia = SentimentIntensityAnalyzer()

    def extract_linguistic_features(self, text):
        """
        Takes raw text, cleans it, and extracts linguistic features predictive of fake news.
        Returns a dictionary of these features to be used by our Model Training classifiers.
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return {
                'cleaned_text': "", 'entity_density': 0, 'sentiment_neg': 0,
                'sentiment_pos': 0, 'sentiment_compound': 0, 'adj_adv_density': 0
            }

        
        tokens = word_tokenize(text)
        
        clean_tokens = [word for word in tokens if word.isalnum() and word.lower() not in self.stop_words]

        
        
        pos_tags = pos_tag(clean_tokens)

        
        
        tree = ne_chunk(pos_tags)
        num_entities = sum(1 for subtree in tree if hasattr(subtree, 'label'))
        entity_density = num_entities / len(clean_tokens) if len(clean_tokens) > 0 else 0

        
        
        
        sentiment_scores = self.sia.polarity_scores(text)

        
        
        num_modifiers = sum(1 for word, tag in pos_tags if tag.startswith('JJ') or tag.startswith('RB'))
        adj_adv_density = num_modifiers / len(clean_tokens) if len(clean_tokens) > 0 else 0

        return {
            'cleaned_text': " ".join(clean_tokens),
            'entity_density': round(entity_density, 4),
            'sentiment_neg': sentiment_scores['neg'],
            'sentiment_pos': sentiment_scores['pos'],
            'sentiment_compound': sentiment_scores['compound'],
            'adj_adv_density': round(adj_adv_density, 4)
        }




if __name__ == "__main__":
    print("TruthLens AI - NLP Pipeline Initialized.")

    
    

    
    

    
    

    
    

    
    
    

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np

def load_model():
    """Load the trained DistilBERT model and tokenizer"""
    model_path = "distilbert"
    
    # Load tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    
    # Load model
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    
    # Set model to evaluation mode
    model.eval()
    
    return model, tokenizer

def predict_sentiment(text, model, tokenizer):
    """Predict sentiment for given text"""
    # Tokenize the text
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors="pt"
    )
    
    # Get prediction
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    # Get predicted class and confidence
    predicted_class = torch.argmax(predictions, dim=1).item()
    confidence = predictions[0][predicted_class].item()
    
    # Map class to sentiment label
    sentiment_labels = {
        0: "Negative",
        1: "Neutral", 
        2: "Positive"
    }
    
    sentiment = sentiment_labels.get(predicted_class, f"Class {predicted_class}")
    
    # Get probabilities for all classes
    probabilities = predictions[0].tolist()
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'probabilities': {
            'Negative': probabilities[0],
            'Neutral': probabilities[1],
            'Positive': probabilities[2]
        }
    }

def test_model():
    """Test the model with sample texts"""
    print("Loading model...")
    model, tokenizer = load_model()
    print("Model loaded successfully!")
    
    # Sample texts for testing
    test_texts = [
        "I love this product! It's amazing and works perfectly.",
        "This is the worst experience I've ever had. Terrible service!",
        "The movie was okay, nothing special but not bad either.",
        "Absolutely fantastic! Best purchase I've ever made!",
        "I'm so disappointed with this. Complete waste of money.",
        "The food was decent, but the service was slow.",
        "Incredible performance! Exceeded all my expectations!",
        "This is terrible quality. I want my money back!",
        "It's fine, I guess. Not great but not terrible.",
        "Amazing results! I'm so happy with this purchase!"
    ]
    
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS RESULTS")
    print("="*60)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n{i}. Text: {text}")
        result = predict_sentiment(text, model, tokenizer)
        
        print(f"   Sentiment: {result['sentiment']}")
        print(f"   Confidence: {result['confidence']:.2%}")
        print(f"   Probabilities:")
        for sentiment, prob in result['probabilities'].items():
            print(f"     {sentiment}: {prob:.2%}")
        print("-" * 60)

if __name__ == "__main__":
    test_model() 
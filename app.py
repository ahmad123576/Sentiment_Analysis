import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np
import plotly.graph_objects as go

@st.cache_resource(show_spinner=False)
def load_model():
    model_path = "distilbert"
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return model, tokenizer

def predict_sentiment(text, model, tokenizer):
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(predictions, dim=1).item()
    confidence = predictions[0][predicted_class].item()
    sentiment_labels = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }
    sentiment = sentiment_labels.get(predicted_class, f"Class {predicted_class}")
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

def main():
    st.title("Sentiment Analysis Web App")
    st.write("Enter text below to analyze its sentiment using your trained DistilBERT model.")

    model, tokenizer = load_model()

    user_input = st.text_area("Enter text for sentiment analysis:", "I love this product! It's amazing and works perfectly.")

    if st.button("Analyze Sentiment"):
        with st.spinner("Analyzing..."):
            result = predict_sentiment(user_input, model, tokenizer)
        st.markdown(f"### Sentiment: **{result['sentiment']}**")
        st.markdown(f"**Confidence:** {result['confidence']:.2%}")

        # Probability bar chart
        st.markdown("#### Class Probabilities:")
        labels = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        fig = go.Figure(go.Bar(x=labels, y=probs, marker_color=['crimson', 'gray', 'green']))
        fig.update_layout(yaxis=dict(title='Probability', range=[0,1]), xaxis=dict(title='Sentiment'))
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Inicjalizacja zasobów NLTK
nltk.download('stopwords')
nltk.download('wordnet')

# Wczytanie danych
df = pd.read_csv("iphone.csv")
df = df.dropna(subset=["reviewDescription"])
df["full_review"] = df["reviewTitle"].fillna("") + ". " + df["reviewDescription"]

# Czyszczenie tekstu (prosty tokenizer)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(tokens)

df["cleaned_review"] = df["full_review"].apply(clean_text)

# Analiza sentymentu
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    return "positive" if polarity > 0.1 else ("negative" if polarity < -0.1 else "neutral")

df["sentiment"] = df["cleaned_review"].apply(get_sentiment)

# Streamlit UI
st.title(" Analiza opinii o produktach (iPhone)")

product_input = st.text_input("Wpisz kod lub nazwę produktu (np. iPhone 13):")

if st.button("OK"):
    if product_input.strip() == "":
        st.warning("Proszę wpisać nazwę lub kod produktu.")
    else:
        results = df[df["full_review"].str.contains(product_input, case=False)]
        if results.empty:
            st.error("Nie znaleziono opinii o podanym produkcie.")
        else:
            # Najczęstsze słowa
            all_words = " ".join(results["cleaned_review"]).split()
            freq_dist = nltk.FreqDist(all_words)
            most_common = freq_dist.most_common(5)
            st.subheader(" 5 najczęstszych słów w recenzjach:")
            for word, count in most_common:
                st.markdown(f"- {word} ({count})")

            # Sentiment
            sentiment_summary = results["sentiment"].value_counts().to_dict()
            st.subheader(" Podsumowanie sentymentu:")
            for sentiment, count in sentiment_summary.items():
                st.markdown(f"- {sentiment.capitalize()}: {count} opinii")

            # WordCloud
            st.subheader(" Chmura słów:")
            text = " ".join(results["cleaned_review"])
            wc = WordCloud(width=800, height=400, background_color='white').generate(text)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)

            # Średnia ocena
            avg_rating = results["ratingScore"].mean()
            st.subheader(" Średnia ocena produktu:")
            st.markdown(f"**{avg_rating:.2f} / 5** na podstawie {len(results)} opinii")

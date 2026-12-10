"""Full NLP pipeline: preprocessing, NER/POS, two sentiment methods, two topic models."""
from __future__ import annotations
import re, json, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/stardew_valley_reviews.csv"
PROC = ROOT / "data/processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (PROC, FIG, TAB): p.mkdir(parents=True, exist_ok=True)


def ensure_nltk():
    for package in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4", "vader_lexicon"]:
        try: nltk.download(package, quiet=True)
        except Exception: pass


def clean_text(text: str, stop_words: set[str], lemmatizer: WordNetLemmatizer) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalpha() and t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def plot_bar(series, title, filename, xlabel="Count"):
    ax = series.sort_values(ascending=True).plot(kind="barh", figsize=(9, 5), title=title)
    ax.set_xlabel(xlabel); ax.set_ylabel(""); plt.tight_layout(); plt.savefig(FIG / filename, dpi=180); plt.close()


def run():
    if not RAW.exists(): raise FileNotFoundError("Raw data missing. Run: python src/collect_reviews.py --target 3000")
    ensure_nltk()
    df = pd.read_csv(RAW).dropna(subset=["review_text"]).copy()
    df["review_text"] = df["review_text"].astype(str)
    df = df[df.review_text.str.strip().ne("")].drop_duplicates(subset="review_text").reset_index(drop=True)
    stop_words = set(stopwords.words("english"))
    # Keep negation words: they are important for sentiment interpretation.
    stop_words -= {"no", "not", "nor", "never", "n't"}
    lemmatizer = WordNetLemmatizer()
    df["clean_text"] = df.review_text.map(lambda x: clean_text(x, stop_words, lemmatizer))
    df = df[df.clean_text.str.len() > 0].reset_index(drop=True)
    df.to_csv(PROC / "cleaned_reviews.csv", index=False)

    # NER and POS using spaCy's pretrained English pipeline.
    try: nlp = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError("spaCy model missing. Run: python -m spacy download en_core_web_sm") from exc
    entity_rows, pos_counter = [], Counter()
    for i, doc in enumerate(nlp.pipe(df.review_text.tolist(), batch_size=64)):
        for ent in doc.ents:
            entity_rows.append({"review_index": i, "entity": ent.text, "label": ent.label_, "description": spacy.explain(ent.label_)})
        pos_counter.update(tok.pos_ for tok in doc if not tok.is_space and not tok.is_punct)
    pd.DataFrame(entity_rows).to_csv(TAB / "named_entities.csv", index=False)
    pd.DataFrame(pos_counter.most_common(), columns=["pos_tag", "token_count"]).to_csv(TAB / "pos_distribution.csv", index=False)
    plot_bar(pd.Series(dict(pos_counter.most_common(12))), "Most frequent POS categories", "pos_distribution.png")
    if entity_rows:
        ent_counts = pd.Series(Counter(x["label"] for x in entity_rows))
        plot_bar(ent_counts, "Named entity label frequency", "ner_labels.png")

    # Sentiment method 1: VADER compound score; method 2: TextBlob polarity.
    vader = SentimentIntensityAnalyzer()
    df["vader_compound"] = df.review_text.map(lambda x: vader.polarity_scores(x)["compound"])
    df["vader_sentiment"] = np.select([df.vader_compound >= 0.05, df.vader_compound <= -0.05], ["positive", "negative"], default="neutral")
    df["textblob_polarity"] = df.review_text.map(lambda x: TextBlob(x).sentiment.polarity)
    df["textblob_sentiment"] = np.select([df.textblob_polarity > 0, df.textblob_polarity < 0], ["positive", "negative"], default="neutral")
    df["steam_recommendation"] = df.get("recommended", pd.Series(index=df.index, dtype=object)).fillna("unknown").str.lower()
    sentiment_comparison = pd.crosstab(df.vader_sentiment, df.textblob_sentiment, normalize="all").round(4)
    sentiment_comparison.to_csv(TAB / "sentiment_method_comparison.csv")
    pd.crosstab(df.vader_sentiment, df.steam_recommendation).to_csv(TAB / "vader_vs_steam_recommendation.csv")
    df.to_csv(PROC / "reviews_with_sentiment.csv", index=False)
    plot_bar(df.vader_sentiment.value_counts(), "VADER sentiment distribution", "vader_sentiment.png")
    plot_bar(df.textblob_sentiment.value_counts(), "TextBlob sentiment distribution", "textblob_sentiment.png")

    # Topic modelling: LDA on counts and NMF on TF-IDF.
    n_topics = 6
    count_vec = CountVectorizer(max_df=0.95, min_df=3, max_features=5000, ngram_range=(1, 2))
    X_count = count_vec.fit_transform(df.clean_text)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch", max_iter=10)
    lda.fit(X_count)
    tfidf_vec = TfidfVectorizer(max_df=0.95, min_df=3, max_features=5000, ngram_range=(1, 2))
    X_tfidf = tfidf_vec.fit_transform(df.clean_text)
    nmf = NMF(n_components=n_topics, random_state=42, init="nndsvda", max_iter=500)
    nmf.fit(X_tfidf)

    def topic_terms(model, feature_names, model_name):
        rows = []
        for topic_idx, weights in enumerate(model.components_):
            terms = [feature_names[i] for i in weights.argsort()[:-16:-1]]
            rows.append({"model": model_name, "topic": topic_idx + 1, "top_terms": ", ".join(terms)})
        return rows
    topics = topic_terms(lda, count_vec.get_feature_names_out(), "LDA") + topic_terms(nmf, tfidf_vec.get_feature_names_out(), "NMF")
    pd.DataFrame(topics).to_csv(TAB / "topic_model_terms.csv", index=False)
    df["lda_topic"] = lda.transform(X_count).argmax(axis=1) + 1
    df["nmf_topic"] = nmf.transform(X_tfidf).argmax(axis=1) + 1
    df.to_csv(PROC / "reviews_with_all_analysis.csv", index=False)
    plot_bar(df.lda_topic.value_counts().sort_index(), "Review distribution across LDA topics", "lda_topic_distribution.png")
    plot_bar(df.nmf_topic.value_counts().sort_index(), "Review distribution across NMF topics", "nmf_topic_distribution.png")

    # Review-level descriptive insights and limitations summary.
    summary = {
        "n_reviews": int(len(df)),
        "positive_recommendation_share": float((df.steam_recommendation == "positive").mean()) if (df.steam_recommendation != "unknown").any() else None,
        "vader_sentiment_share": df.vader_sentiment.value_counts(normalize=True).round(4).to_dict(),
        "textblob_sentiment_share": df.textblob_sentiment.value_counts(normalize=True).round(4).to_dict(),
        "vader_textblob_agreement": float((df.vader_sentiment == df.textblob_sentiment).mean()),
        "average_review_word_count": float(df.review_text.str.split().str.len().mean()),
        "topics_file": "outputs/tables/topic_model_terms.csv",
        "interpretation_note": "Topic labels must be assigned by reading top terms and representative reviews; do not infer a topic name from a single word."
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Analysis complete. Outputs saved under {OUT}")

if __name__ == "__main__": run()

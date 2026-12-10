# Amazon Customer Review Analysis Using NLP

This individual NLP project analyses a public Amazon customer-review dataset. The notebook covers data acquisition, text preprocessing, NER, POS tagging, two sentiment methods (VADER and TextBlob), and two topic-modelling methods (LDA and NMF).

## Dataset
- Source: [Cleanlab/amazon-reviews on Hugging Face](https://huggingface.co/datasets/Cleanlab/amazon-reviews)
- Training split used: 5,000 reviews
- Fields: `review_text`, `label` (positive/negative)
- License stated on the dataset page: MIT
- The dataset is not limited to one named product. Interpret results as patterns in this dataset, not as claims about a single product.

## Run in Google Colab
1. Download this repository as a ZIP and extract it in Colab under `/content/stardew_nlp_project`.
2. Open `notebooks/NLP_Complete_Analysis.ipynb`.
3. Run cells from top to bottom. The data acquisition cell downloads the CSV from Hugging Face and saves it under `data/raw/amazon_reviews.csv`.
4. Run all analysis sections and inspect the actual outputs before writing conclusions.

## Methods
- Preprocessing: URL/HTML removal, lowercasing, tokenisation, stopword removal, lemmatisation (negations retained).
- NER/POS: spaCy English model.
- Sentiment: VADER and TextBlob.
- Topic modelling: LDA on count vectors and NMF on TF-IDF.

## Outputs
The notebook exports cleaned/analysed review data, entity and POS tables, sentiment comparisons, topic terms, and figures under `data/processed/` and `outputs/`.

## Important note
The Steam endpoint returned an HTML page rather than review JSON in the tested environment, so Steam collection was not reliable. This version uses the public dataset above instead. Update the class source-selection spreadsheet to reflect this dataset and confirm that another student has not selected the same source.

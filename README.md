# Sentiment analysis of YouTube comments on Milano Cortina 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hueterman/milano-cortina-sentiment-analysis/blob/main/notebooks/milano_cortina_sentiment_analysis.ipynb)

An end-to-end NLP project on sports data: I collect the comments of an Olympic ice hockey final from YouTube, label them with a pretrained DistilBERT model, and test whether recurrent networks trained from scratch (a simple RNN and an LSTM encoder-decoder) can reproduce those labels with so little data.

## Research question

*How far can small recurrent networks trained from scratch imitate a pretrained sentiment model on a few hundred noisy, real-world sports comments, and how reliable is that comparison?*

## Key findings

| Model (test set, n = 78, 3 seeds) | Accuracy (mean) | Range across seeds | Macro-F1 (mean) |
|---|---|---|---|
| Majority-class baseline | 0.564 | – | – |
| Simple RNN | 0.547 | 0.513 – 0.577 | 0.47 |
| Seq2Seq (LSTM encoder-decoder) | **0.667** | 0.551 – 0.744 | **0.59** |

- The Seq2Seq model beat the baseline on average and had a lower validation loss than the simple RNN in all 9 hyperparameter configurations. The simple RNN did not beat the baseline.
- The advantage is **modest and unstable**: with seed 0 the Seq2Seq model collapsed to predicting "positive" for every comment, while seeds 1 and 2 recovered 50 % and 62 % of the negative comments.
- Both models overfit from the first epochs (training accuracy ≈ 0.97–0.99 vs. validation ≈ 0.55–0.65). The embedding layer holds 95 % (RNN) and 69 % (Seq2Seq) of the parameters, which is the main reason.
- Accuracy alone is misleading with a majority class, so the analysis reports per-class recall and macro-F1.

## Pipeline

1. **Collection** – YouTube Data API v3 (`commentThreads` + `comments` for replies): 523 comments (301 top-level, 222 replies).
2. **Labelling** – `distilbert-base-uncased-finetuned-sst-2-english` (positive / negative). The notebook documents its failure modes: sarcasm, hockey slang, neutral comments forced into a class, non-English text.
3. **Cleaning and EDA** – removal of links, mentions and emojis; negations are preserved; comments in other alphabets or emoji-only are dropped (389 Latin-alphabet comments, 386 after cleaning). No relationship between comment length and sentiment was found (point-biserial r = −0.034).
4. **Models** – Embedding → SimpleRNN → Dense, and an LSTM encoder with a one-step LSTM decoder → Dense. Vocabulary built from the training split only; max length 39 (95th percentile).
5. **Training and tuning** – Adam, binary cross-entropy, `EarlyStopping` on validation loss; batch size (8, 16, 32) and units (16, 32, 64) chosen on a separate validation set.
6. **Evaluation** – the test set is used once, with 3 seeds per model, confusion matrices, per-class recall and macro-F1.

## Limitations

- **Labels are not human ground truth.** They come from DistilBERT, so the models measure fidelity to that model, not to real opinion.
- Small data (386 comments, about 250 for training) and a small test set (95 % CI around ±11 points); strong seed dependence.
- A single video with a polarised audience; 17.3 % of test words are out of vocabulary.
- No language filtering inside the Latin alphabet; accented letters are removed by the cleaning step.

Suggested next steps (also discussed in the notebook): pretrained embeddings, a social-media-specific sentiment model, human-labelled sub-sample, and fine-tuning a small Transformer instead of training RNNs from scratch.

## Repository structure

```
├── notebooks/milano_cortina_sentiment_analysis.ipynb   # full analysis
├── data/milano_cortina_comments_anonymized.csv   # the 523 comments, anonymised
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

The notebook is designed for **Google Colab** (it reads the API key from Colab Secrets).

1. Open it with the Colab badge above.
2. Create a YouTube Data API v3 key in Google Cloud and store it in Colab *Secrets* as `YOUTUBE_API_KEY` (never paste it into the notebook).
3. Run all cells. The first cell installs and imports every dependency.

To run locally, `pip install -r requirements.txt` and replace the Colab `userdata.get(...)` call with an environment variable. Because the video's comments change over time, a new download may differ slightly from the 523 comments analysed here; `data/` contains the anonymised dataset used.

## Data and privacy

The dataset contains public YouTube comments. Author names, comment IDs and `@mentions` were removed or replaced, and the user handles in the saved notebook outputs were anonymised. Comment text can still contain personal information written by the commenters themselves; if you are the author of a comment and want it removed, open an issue. Use of the YouTube API is subject to YouTube's Terms of Service.

## Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · statsmodels · TensorFlow/Keras · Hugging Face Transformers · NLTK · emoji · Google API client · Matplotlib

## License

Code released under the MIT License (see `LICENSE`). The comment texts remain the property of their authors.

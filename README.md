# ElevvoPathways-NaturalLanguageProcessing

## 🧩 Task 1: Sentiment Analysis on Product Reviews

Goal:
Analyze product reviews (IMDb or Amazon dataset) to determine whether the sentiment is positive or negative.

Steps:

Load dataset using Pandas

Clean and preprocess text:

Lowercasing

Remove punctuation and stopwords

Tokenization and optional lemmatization

Convert text to numerical form using TF-IDF or CountVectorizer

Train binary classifiers:

Logistic Regression

Naive Bayes (bonus comparison)

Evaluate performance (Accuracy, Confusion Matrix)

Bonus:

Visualize most frequent positive and negative words using bar plots or word clouds.

Libraries Used:
pandas, numpy, nltk, sklearn, matplotlib, wordcloud



## 📰 Task 2: News Category Classification

Goal:
Classify news articles (AG News dataset) into categories such as Sports, Business, Politics, Technology, etc.

Steps:

Preprocess text (tokenization, stopword removal, lemmatization)

Convert to features using TF-IDF or word embeddings

Train multiclass classifiers:

Logistic Regression

SVM or Random Forest

(Optional) XGBoost or LightGBM

Evaluate accuracy and classification report

Bonus:

Visualize most frequent words per category using bar plots or word clouds

Train a simple Neural Network (Keras) for comparison

Libraries Used:
pandas, nltk, sklearn, matplotlib, keras, wordcloud



## 🧾 Task 3: Fake News Detection

Goal:
Detect whether a news article is real or fake using the Fake and Real News Dataset (Kaggle).

Steps:

Preprocess text (title + content)

Remove stopwords and apply lemmatization

Convert to TF-IDF vectors

Train models:

Logistic Regression

Support Vector Machine (SVM)

Evaluate using Accuracy and F1-score

Bonus:

Visualize common words in fake vs real news with word clouds

Libraries Used:
pandas, nltk, sklearn, matplotlib, wordcloud


## 🧮 Task 4: Topic Modeling on News Articles

Goal:
Use unsupervised learning to discover hidden topics in a collection of news articles using the BBC News dataset.

Steps:

Preprocess text (tokenization, lowercasing, stopword removal)

Apply Latent Dirichlet Allocation (LDA) and extract top keywords per topic

Display dominant topics per document

(Bonus) Compare LDA vs. NMF performance

Visualization:

Use pyLDAvis to visualize topic-word distributions

Generate word clouds for each topic

Libraries Used:
pandas, nltk, gensim, pyLDAvis, matplotlib, sklearn, wordcloud


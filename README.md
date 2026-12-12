# Fake News Detection Using Machine Learning

**Course:** DAI 311 – Machine Learning Lab  
**Authors:** Amna and Sara

We trained two classifiers to predict whether an English news article is labeled **Fake** or **Real** in the ISOT dataset. Each prediction uses the article's title and text.

## How to run the project

1. Download `Amna_Sara_project.ipynb` from this repository.
2. Download the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) and extract `Fake.csv` and `True.csv`. Place both files in the same folder as the notebook.
3. Open a terminal in that folder and install the required packages:

   ```bash
   python -m pip install notebook pandas matplotlib scikit-learn joblib
   ```

4. Open the notebook:

   ```bash
   jupyter notebook Amna_Sara_project.ipynb
   ```

5. Run all cells from top to bottom to reproduce the results and the demo.

## Method

After removing blank articles and duplicate article text, 38,639 articles remained. We used a stratified split of 60% for training, 20% for validation, and 20% for testing to keep similar proportions of Fake and Real articles in each set.

We combined each article's title and text and converted them into numerical features using TF-IDF. We fitted TF-IDF on the training articles only, then used the same vocabulary and weights for validation and testing.

## Model selection

We compared Multinomial Naive Bayes and Logistic Regression on the same validation articles.

| Model | Validation accuracy | F1 score for Fake |
|---|---:|---:|
| Multinomial Naive Bayes | 93.89% | 0.9304 |
| Logistic Regression | 98.24% | 0.9804 |

We selected **Logistic Regression** because it achieved the higher F1 score for the Fake class. This metric considers both how many Fake articles the model detects and how often its Fake predictions are correct.

## Test results and error analysis

On 7,728 held-out test articles, Logistic Regression achieved **98.24% accuracy** and an **F1 score of 0.9804** for the Fake class. It missed 97 articles labeled Fake and incorrectly classified 39 articles labeled Real as Fake. Part G shows the confusion matrix and an example of each error type.

We also removed the word “Reuters” from five validation articles and compared their predictions before and after the edit. All five retained their Real prediction.

## Notebook demo

In **Part H**, the trained model predicts the label of a test article. The notebook displays the headline, the predicted label, and the dataset label for comparison. It also saves the fitted TF-IDF vectorizer and classifier together as `fake_news_model.joblib`.

The model learns patterns in the dataset's language. Verifying the factual claims in an article requires independent evidence.

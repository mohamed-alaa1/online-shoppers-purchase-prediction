# Online Shoppers Purchase Prediction

Data Mining (AIE323) final project, Alamein International University.
Project 6: E-Commerce Purchase Prediction and Behavior Mining.

We use the UCI Online Shoppers Purchasing Intention dataset to predict if a browsing session ends with a purchase, and K-Means to group sessions by browsing behavior. The trained models are used in a Streamlit app where you can score one session, upload a CSV of sessions, and look at the segments and patterns we found.

Live app: https://aiu-online-shoppers.streamlit.app

GitHub: https://github.com/mohamed-alaa1/online-shoppers-purchase-prediction

## Team

| # | Name | Student ID |
|---|------|------------|
| 1 | Mohamed Alaa Fathy | 23100830 |
| 2 | Ahmed Ali Saleh Mohamed Elhagry | 23102246 |
| 3 | Ahmed Abdelsalam Soliman Dwedar | 23100757 |
| 4 | Youssef Barakat Mohamed Aboyoussef | 23101613 |
| 5 | Mahmoud Hossam Fath Elsaied | 23101597 |
| 6 |  |  |

## Dataset

Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository (id 468):
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

12,330 sessions, 17 input columns and the target `Revenue` (15.5% of sessions are purchases). The CSV is included in `data/`.

## Folders

```
app.py                  Streamlit app
bonus.py                project question matching and what-if scoring
features.py             feature engineering, used by the notebook and the app
notebooks/              the full analysis notebook (EDA, preprocessing, models, tuning, K-Means)
models/                 saved pipelines, model_info.json, test set predictions
data/                   dataset and a small sample file for the app
figures/                all figures from the notebook
report/                 project report (docx and pdf)
presentation/           slides
requirements.txt        packages needed to run the app
requirements-dev.txt    extra packages to re-run the notebook
```

## Run the app locally

Python 3.12 was used.

```
python -m venv .venv
.venv\Scripts\activate          (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project bonus

In **Smart assistant**, type a question about the project. We use TF-IDF, a way of weighting words and short phrases, to match a question to a topic. We take the answer from the dataset, saved model results, or your last prediction. The assistant asks for a rephrasing when it cannot match the question.

| Question to try | Verified result |
|---|---|
| What percentage of visits bought something? | 1,908 of 12,205 sessions ended in a purchase (15.63%) after removing exact duplicates. |
| Do first-time shoppers buy more often than repeat visitors? | 24.93% of new visitor sessions and 14.09% of returning visitor sessions ended in a purchase. |
| Which browsing group bought most often? | The high page value group had a 66.24% purchase rate across 1,259 training sessions. |

In **What-if simulator**, choose Training defaults or score a session and use it as the original. Pick a scenario or edit the inputs directly. The app scores both rows with the saved random forest and K-Means models and shows the probability, decision, and segment for each.

| Scenario with training defaults | Original | Modified | What changed |
|---|---:|---:|---|
| Set page value to 30 | 0.17% | 87.59% | The estimate crossed the 63.15% decision threshold. The session moved to the high page value segment. |
| Use 45 product pages and 1,700 seconds | 0.17% | 0.47% | The estimate rose slightly. The decision and segment stayed the same. |
| Set bounce rate to 0.05 and exit rate to 0.08 | 0.17% | 0.68% | The estimate stayed below 1%. The segment changed to short product browsing. |

These changes show how the models respond for one session. They do not establish causation. Page value can reflect a transaction and may be unavailable early in a session.

## Re-run the notebook

```
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/online_shoppers_project.ipynb
```

Running the notebook trains everything again and overwrites the files in `models/` and `figures/`. It takes around 10 minutes, most of it is the hyperparameter search.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "Create app", choose the repository, branch `main` and main file `app.py`.
4. Under advanced settings pick Python 3.12, then deploy.
5. Copy the app link into the "Live app" line at the top of this file and into the report.

For the existing deployment, publish the updated files to its linked `main` branch. Open the live app and repeat the three questions and three scenarios above before recording the final demo. The bonus uses the same requirements and model files.

## Results

Final model: random forest with balanced class weights, tuned with RandomizedSearchCV, decision threshold 0.632 (chosen from out-of-fold predictions on the training set).

| Metric (test set) | Value |
|---|---|
| ROC-AUC | 0.933 |
| PR-AUC | 0.742 |
| Precision | 0.668 |
| Recall | 0.717 |
| F1 | 0.692 |
| False alarm rate | 0.066 |

The baseline (always predicting the buyer rate) has a PR-AUC of 0.156. Details for all models are in the notebook and in the "Model performance" tab of the app.

K-Means found 5 session segments, from one-page bouncers (0.5% buy) to sessions that reach pages with a page value (66% buy).

The predictions are estimates based on past sessions from one shop. They are not certain and should not be the only reason for a decision.

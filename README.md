# Complaint analyzer

Routes consumer finance complaints to the right product team, suggests the three most likely issues, and passes a complaint to a person when it isn't sure.

**[Try the live demo](https://complaint-router123.streamlit.app/)**

**On 6,760 newer complaints it had never seen, it routed 77% on its own and was right 90% of the time.** The rest go to a person.

| Clear complaint | Vague complaint |
| --- | --- |
| *"A collection agency keeps calling me about a medical bill I already paid. I asked them for proof in writing and they never sent anything."* | *"I am very unhappy with how this company treated me."* |
| ![Routed to Debt collection with 99% confidence](images/confident.png) | ![Not sure, 45% confidence, sent to a person](images/not-sure.png) |

**Status:** routing and issue suggestions work. An LLM comparison comes next.

## Results

Trained on 27,306 complaints and tested on 6,760 newer ones (July 6 to August 11, 2026). Run on December 22, 2026.

**Which product team should get it?**

| Model | Accuracy | Macro F1 | Share answered | Accuracy when answering |
| --- | --- | --- | --- | --- |
| Always guess the most common product | 23.1% | | | |
| TF-IDF + logistic regression | 81.9% | 0.74 | 74.9% | 90.3% |
| Embeddings (MiniLM) + logistic regression | 79.1% | 0.72 | 68.6% | 90.0% |
| **Blend of both** (best on validation) | **82.0%** | **0.74** | **77.3%** | **90.2%** |

**Which of 61 issues is it?**

| Model | Accuracy | Right issue in top 3 | Share answered | Accuracy when answering |
| --- | --- | --- | --- | --- |
| Always guess the most common issue | 10.8% | | | |
| TF-IDF + logistic regression | 52.5% | 78.9% | 9.9% | 89.0% |
| Embeddings (MiniLM) + logistic regression | 49.6% | 75.8% | 6.7% | 87.1% |
| **Blend of both** (best on validation) | **53.8%** | **79.0%** | **10.7%** | **87.3%** |

**What I learned.** I first predicted the issue, and better features barely helped. The errors showed why: the 15 most confused pairs made up about 36% of validation mistakes, and many were on the same topic. So I changed the question. Predicting the product is easier, and it is also the first decision a company has to make. The issue is now a shortlist for a person to choose from.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run.py download
python run.py compare    # TF-IDF, embeddings and a blend of both
python run.py compare --label product   # which team should get it
python run.py overlaps   # which issues get mixed up
streamlit run app.py
```

`python run.py demo` builds the small TF-IDF models for the public demo in `demo/`. They contain no complaint text. The demo skips the embedding model to stay light, so its scores are slightly lower than the blend and are shown on the page.

If your computer struggles, train on less data: `python run.py compare --max-rows 20000`. For the fast baseline alone, use `python run.py train`.

## Data

The CFPB removed complaint narratives from its live database in September 2026. This project uses the public [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), May to August 2026 by default.

## Design choices

- **Split by time.** The model trains on older complaints and is tested on newer ones, as it would be in real use.
- **Copies removed.** Many complaints are the same template letter: 4,346 of 44,336 (9.8%) were copies. Without this step, copies would appear in both train and test and inflate the scores.
- **Allowed to abstain.** The confidence cutoff is chosen on validation data to reach 90% accuracy, then checked on the test set.
- **Best model chosen on validation.** Test scores are only for reporting. The mistakes and overlaps reports also use validation data.
- **Too little detail means "not sure".** Testing the live demo showed that the word-only model could be 86% confident from two common words. The demo now needs at least five known words or phrases before it answers.
- **Rare issues count.** Issues too rare to learn stay in the test set and count as mistakes.

## Limits

- Complaints are not a representative sample of all customers.
- The label is the issue the consumer picked, which can be wrong or overlap with another.
- Only exact copies are removed (ignoring case, digits and punctuation). Lightly edited templates remain.

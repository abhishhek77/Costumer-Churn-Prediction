live at: https://kkzhmgnzffeh6qde2qftwa.streamlit.app/

# Customer Churn Prediction: End-to-End Data Science Project

Predict which telecom customers are about to leave, and decide **who is worth contacting** based on business cost, not just accuracy.

## Why this project
Churn is a classic business problem: keeping a customer is cheaper than acquiring one. This project goes beyond a notebook: data cleaning, feature engineering, model comparison with cross-validation, a **profit-based decision threshold**, explainability, and a **Streamlit app** to score customers.

## Results (on the included dataset)
| Model | 5-fold CV ROC-AUC |
|---|---|
| Logistic Regression | **0.820** |
| Gradient Boosting | 0.811 |
| Random Forest | 0.808 |

- Held-out test ROC-AUC **0.827**, PR-AUC **0.655**
- Profit-optimal threshold **0.30** (instead of the default 0.50) -> recall on churners **93%**
- Net profit on the test set: **$42.9k** vs $36.7k contacting everyone vs $0 doing nothing, under the stated assumptions ($20 per offer, $300 value per saved customer, 50% offer success)
- Main churn drivers: contract type, tenure, monthly charges, tech support, payment method

![evaluation](reports/evaluation.png)

> **Note on data:** the included `data/churn.csv` is **synthetic** (Telco-style schema) so the project runs anywhere. Logistic Regression wins partly because the synthetic signal is mostly linear. To use real data, download the IBM *Telco Customer Churn* dataset from Kaggle, keep only these columns, save it as `data/churn.csv`, and rerun. Update the numbers above with your real results before putting them on a resume.

## Project structure
```
src/generate_data.py   # creates synthetic dataset
src/train.py           # cleaning, features, CV model comparison, threshold, plots
app.py                 # Streamlit app
models/                # saved pipeline + metrics.json
reports/evaluation.png
```

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # skip if using real data
python src/train.py
streamlit run app.py
```

## Key decisions (good interview talking points)
1. **Pipeline + ColumnTransformer** so preprocessing is fit only on training folds (no data leakage).
2. **Stratified CV** because classes are imbalanced (~31% churn); reported ROC-AUC *and* PR-AUC.
3. **Threshold chosen by expected profit**, not 0.5: a missed churner costs more than an unnecessary offer.
4. **Simple model won**: I kept Logistic Regression because it was best in CV and is interpretable. Complexity only if it earns it.
5. **Permutation importance** on held-out data to explain drivers to non-technical stakeholders.

## Limitations / next steps
- Validate on real data and time-based splits; add calibration (Platt/isotonic).
- Add SHAP for per-customer explanations; A/B test the retention offer to measure true uplift.
- Dockerize and deploy on Streamlit Community Cloud.

## Resume bullet
*Built an end-to-end customer churn model (scikit-learn, Streamlit); selected the model via 5-fold CV (ROC-AUC 0.83) and tuned the decision threshold to maximize retention profit, reaching 93% recall on churners; deployed an interactive risk-scoring app.*

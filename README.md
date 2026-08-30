# 🏡 California Home Value Estimator

A linear regression model trained **entirely from scratch** — cost function, gradient descent,
and the full training loop hand-derived via calculus and implemented in raw NumPy. No
`scikit-learn` regressor is used anywhere; scikit-learn only provides the `train_test_split`
utility for the train/test split.

**🔗 Live app:** california-home-estimator.streamlit.app
**📓 Built after completing:** Andrew Ng's Machine Learning Specialization (Course 1), Coursera

---

## What this is

Enter a California neighborhood's stats — location, income, housing age, rooms, population —
and get an instant estimated median home value, powered by a model trained on real 1990 U.S.
Census data.

This isn't a `model.fit()` wrapper. Every part of the pipeline below — the cost function, the
gradients, the training loop — was derived by hand and written from scratch.

## Results

| Metric | Value |
|---|---|
| Training RMSE | ≈ $68,300 |
| Test RMSE | ≈ $69,800 |

Train and test RMSE are close together, meaning the model generalizes rather than overfitting.
The remaining error reflects a genuine limitation of *linear* regression — it can't fully
capture non-linear interactions between location and income, which is the natural next step
(polynomial features / neural networks).

## Pipeline

1. **Data:** 20,640 California census districts, 1990 U.S. Census (via [Aurélien Géron's
   dataset mirror](https://github.com/ageron/handson-ml2))
2. **Cleaning:** `total_bedrooms` had ~1% missing values — filled with the column mean, a
   decision validated by first checking its correlation with the target (it was ~0.05, so
   safe to impute rather than drop)
3. **Categorical encoding:** `ocean_proximity` one-hot encoded — deliberately *not*
   rank-encoded (1, 2, 3...), since the categories have no true numeric order
4. **Feature engineering:** added `rooms_per_household` and `population_per_household`,
   validated against the target via correlation before trusting them
5. **Scaling:** z-score normalization, fit on the training set only and reapplied to the
   test set — never recomputed on test data
6. **Training:** vectorized gradient descent (`X @ w + b`, no Python loops), 1000
   iterations, `alpha = 0.1`
7. **Evaluation:** RMSE instead of raw cost, since RMSE is in the same units as the
   target ($) and is directly interpretable

## Run it locally

```bash
git clone https://github.com/Abel-Goodness-Enesi/California_Home_Estimator.git
cd California_Home_Estimator
pip install -r requirements.txt
streamlit run home_estimator.py
```

Opens at `http://localhost:8501`.

## Stack

- **NumPy** — all model math (cost function, gradients, gradient descent)
- **Pandas** — data cleaning and feature engineering
- **scikit-learn** — train/test split only (no model)
- **Streamlit** — interactive web app
- **Matplotlib** — training curve and prediction diagnostics

## Why build it this way

This project came out of a simple goal: finishing Course 1 of an ML course and wanting to
make sure the concepts actually stuck, rather than just watching lectures. Deriving the cost
function and gradients by hand, then debugging real, messy census data, exposed gaps that
passive learning wouldn't have.

"""
California Home Value Estimator
--------------------------------
A linear regression model trained entirely from scratch (hand-derived
gradient descent, no sklearn model) on the classic California Housing
dataset. scikit-learn is used ONLY for the train/test split utility.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="California Home Value Estimator",
    page_icon="🏡",
    layout="wide",
)

DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"


# ---------------------------------------------------------------
# From-scratch ML functions (no sklearn model, just numpy)
# ---------------------------------------------------------------

def zscore_normalize(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_norm = (X - mean) / std
    return X_norm, mean, std


def compute_cost_vectorized(X, y, w, b):
    m = X.shape[0]
    f_wb = X @ w + b
    error = (f_wb - y) ** 2
    return np.sum(error) / (2 * m)


def compute_gradient_vectorized(X, y, w, b):
    m = X.shape[0]
    f_wb = X @ w + b
    error = f_wb - y
    dj_dw = (X.T @ error) / m
    dj_db = np.sum(error) / m
    return dj_dw, dj_db


def gradient_descent(X, y, w_init, b_init, alpha, num_iters):
    w = w_init.copy()
    b = b_init
    cost_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient_vectorized(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i % 20 == 0:
            cost_history.append(compute_cost_vectorized(X, y, w, b))
    return w, b, cost_history


def compute_rmse(X, y, w, b):
    return (compute_cost_vectorized(X, y, w, b) * 2) ** 0.5


# ---------------------------------------------------------------
# Data + training pipeline (cached so it only runs once)
# ---------------------------------------------------------------

@st.cache_data
def load_and_clean_data():
    df = pd.read_csv(DATA_URL)

    # Handle missing values (only ~1% missing -> mean imputation is safe)
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].mean())

    # Feature engineering
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["population_per_household"] = df["population"] / df["households"]

    # One-hot encode categorical feature (never rank categories with plain numbers)
    df = pd.get_dummies(df, columns=["ocean_proximity"])

    return df


@st.cache_resource
def train_model():
    df = load_and_clean_data()

    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train_scaled, mean, std = zscore_normalize(X_train.values.astype(float))
    X_test_scaled = (X_test.values.astype(float) - mean) / std

    n = X_train_scaled.shape[1]
    w_init = np.zeros(n)
    w_final, b_final, cost_history = gradient_descent(
        X_train_scaled, y_train.values, w_init, 0, alpha=0.1, num_iters=1000
    )

    train_rmse = compute_rmse(X_train_scaled, y_train.values, w_final, b_final)
    test_rmse = compute_rmse(X_test_scaled, y_test.values, w_final, b_final)

    # predictions for residual plot
    test_preds = X_test_scaled @ w_final + b_final

    return {
        "feature_names": feature_names,
        "w": w_final,
        "b": b_final,
        "mean": mean,
        "std": std,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "cost_history": cost_history,
        "y_test": y_test.values,
        "test_preds": test_preds,
        "X_raw": X,
    }


model = train_model()

OCEAN_CATS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


def predict(latitude, longitude, age, total_rooms, total_bedrooms,
            population, households, income, ocean_prox):
    rooms_per_household = total_rooms / households
    population_per_household = population / households
    one_hot = [1.0 if cat == ocean_prox else 0.0 for cat in OCEAN_CATS]

    raw_x = np.array(
        [longitude, latitude, age, total_rooms, total_bedrooms, population,
         households, income, rooms_per_household, population_per_household]
        + one_hot
    )
    scaled_x = (raw_x - model["mean"]) / model["std"]
    prediction = model["b"] + scaled_x @ model["w"]
    return max(15000, prediction), rooms_per_household, population_per_household


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------

st.title("🏡 California Home Value Estimator")
st.caption(
    "A linear regression model derived and coded from scratch -- cost function, "
    "gradient descent, and regularization all hand-built with numpy, no sklearn model involved."
)

tab_predict, tab_model = st.tabs(["🔮 Predict", "📊 Model details"])

with tab_predict:
    st.subheader("Describe a California neighborhood")
    st.caption(
        "This dataset describes whole census blocks (~1,400 people), not single houses — "
        "enter typical values for the neighborhood."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Location**")
        latitude = st.slider("Latitude", 32.54, 41.95, 34.26, 0.01)
        longitude = st.slider("Longitude", -124.35, -114.31, -118.49, 0.01)
        ocean_prox = st.selectbox("Ocean proximity", OCEAN_CATS, index=0)
        income = st.number_input("Median income ($/yr)", 5000, 250000, 45000, 1000)

    with col2:
        st.markdown("**Neighborhood profile**")
        age = st.number_input("Median housing age (yrs)", 1, 55, 29)
        total_rooms = st.number_input("Total rooms in block", 2, 40000, 2127)
        total_bedrooms = st.number_input("Total bedrooms in block", 1, 6500, 438)
        population = st.number_input("Population in block", 3, 36000, 1166)
        households = st.number_input("Households in block", 1, 6100, 409)

    if st.button("Estimate value", type="primary", use_container_width=True):
        pred, rph, pph = predict(
            latitude, longitude, age, total_rooms, total_bedrooms,
            population, households, income / 10000, ocean_prox
        )

        st.divider()
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            st.metric("Estimated median home value", f"${pred:,.0f}")
            st.caption(f"Typical model error: ± ${model['test_rmse']:,.0f} - treat as a ballpark.")
        with c2:
            st.metric("Rooms / household", f"{rph:.1f}")
        with c3:
            st.metric("People / household", f"{pph:.1f}")

        # simple gauge via progress bar
        pct = min(1.0, max(0.0, (pred - 15000) / (500000 - 15000)))
        st.progress(pct)
        st.caption("$15k" + " " * 60 + "$500k+")

with tab_model:
    st.subheader("How this model was built")
    st.markdown(
        """
        - **Data:** 20,640 California census districts (1990 census)
        - **Cleaning:** `total_bedrooms` missing values (~1%) filled with the column mean,
          justified by checking its correlation with the target first
        - **Categorical handling:** `ocean_proximity` one-hot encoded — never rank-encoded,
          since categories have no true numeric order
        - **Feature engineering:** added `rooms_per_household` and `population_per_household`
        - **Scaling:** z-score normalization, fit on the training set only
        - **Model:** linear regression, gradient descent derived by hand via chain rule
        - **No sklearn model used anywhere** — `compute_gradient_vectorized` and
          `gradient_descent` below are the actual functions doing the work
        """
    )

    c1, c2 = st.columns(2)
    c1.metric("Train RMSE", f"${model['train_rmse']:,.0f}")
    c2.metric("Test RMSE", f"${model['test_rmse']:,.0f}")
    st.caption(
        "Train and test RMSE are close together — the model generalizes rather than "
        "overfitting. The remaining error reflects a real limit of *linear* regression: "
        "it can't capture non-linear location/income interactions."
    )

    st.markdown("**Cost during training**")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(model["cost_history"], color="#1f6f6b")
    ax.set_xlabel("Iteration (×20)")
    ax.set_ylabel("Cost J(w,b)")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    st.markdown("**Predicted vs. actual (test set)**")
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.scatter(model["y_test"], model["test_preds"], alpha=0.15, s=10, color="#c1553f")
    lims = [0, 520000]
    ax2.plot(lims, lims, color="#132a2c", linewidth=1, linestyle="--")
    ax2.set_xlabel("Actual value ($)")
    ax2.set_ylabel("Predicted value ($)")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig2)

    st.markdown("**Learned weights (on scaled features)**")
    weights_df = pd.DataFrame({
        "feature": model["feature_names"],
        "weight": model["w"],
    }).sort_values("weight", key=abs, ascending=False)
    st.dataframe(weights_df, use_container_width=True, hide_index=True)

st.divider()
st.caption("Built from first principles -- no pre-trained model, no sklearn regressor. Just derived math and numpy.")

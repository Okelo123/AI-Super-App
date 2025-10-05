# ai_super_app.py
# AI Super App: AutoML + Advanced ML + Time Series + Explainability
# Save as ai_super_app.py and run: streamlit run ai_super_app.py

import streamlit as st
st.set_page_config(layout="wide", page_title="AI Super App")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)

# Base models
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

# Optional heavy libs
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    import pmdarima as pm
    PMDARIMA_AVAILABLE = True
except Exception:
    PMDARIMA_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, LSTM
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

st.title("🚀 AI Super App — AutoML · Advanced ML · Time Series · Explainability")

# -------------------------
# Utility functions
# -------------------------
def downcast_df(df):
    """Downcast numeric columns to float32 to save memory."""
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    for c in df.select_dtypes(include=["int64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    return df

def detect_problem_type(y):
    """Heuristic to detect classification vs regression vs timeseries."""
    if pd.api.types.is_datetime64_any_dtype(y) or pd.api.types.is_period_dtype(y):
        return "timeseries_time"
    # numeric continuous? many unique values -> regression
    unique = y.nunique(dropna=True)
    dtype = y.dtype
    if dtype == object or not pd.api.types.is_numeric_dtype(dtype):
        return "classification"
    # numeric
    if unique <= 20:
        return "classification"
    return "regression"

def safe_sample(df, frac):
    if frac < 1.0:
        return df.sample(frac=frac, random_state=42)
    return df

def try_fit_model(model, X_train, y_train):
    try:
        model.fit(X_train, y_train)
        return model, None
    except Exception as e:
        return None, str(e)

# -------------------------
# Sidebar: Data upload + global settings
# -------------------------
st.sidebar.header("Data & Settings")
uploaded = st.sidebar.file_uploader("Upload CSV (or leave empty to load demo)", type=["csv"])

subsample_frac = st.sidebar.slider("Subsample fraction (for large data)", 0.05, 1.0, 1.0, 0.05)
max_cv_folds = st.sidebar.slider("CV folds (for AutoML)", 2, 10, 5, 1)
random_seed = st.sidebar.number_input("Random seed", value=42, step=1)

# Show warnings about missing heavy libs
if not XGBOOST_AVAILABLE:
    st.sidebar.warning("xgboost not available — install `xgboost` for better performance.")
if not SHAP_AVAILABLE:
    st.sidebar.info("shap not available — install `shap` to enable explainability.")
if not PMDARIMA_AVAILABLE:
    st.sidebar.info("pmdarima not available — ARIMA disabled.")
if not PROPHET_AVAILABLE:
    st.sidebar.info("prophet not available — Prophet disabled.")
if not TF_AVAILABLE:
    st.sidebar.info("tensorflow not available — LSTM disabled.")

# -------------------------
# Load data (demo or uploaded)
# -------------------------
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception:
        uploaded.seek(0)
        df = pd.read_csv(uploaded, encoding="latin-1")
    st.sidebar.success(f"Loaded {uploaded.name} — {df.shape[0]} rows, {df.shape[1]} cols")
else:
    st.sidebar.info("No file uploaded — using small demo (AirPassengers & Iris examples).")
    # minimal demo: iris for classification/regression; airline for timeseries
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["demo_time"] = pd.date_range(start="2020-01-01", periods=len(df), freq="D")

# allow subsampling to reduce memory
if subsample_frac < 1.0:
    df = safe_sample(df, subsample_frac)

# Downcast numeric types to reduce memory
df = downcast_df(df)

st.write("## Dataset preview")
st.dataframe(df.head())

# Tabs for major features
tab = st.tabs(["AutoML", "Advanced ML (GridSearch)", "Time Series", "Explainability", "Model Export"])

# -------------------------
# COMMON PREPROCESSING helpers
# -------------------------
def preprocess_Xy(df, target_col, drop_cols=None):
    df_proc = df.copy()
    if drop_cols:
        df_proc = df_proc.drop(columns=drop_cols, errors="ignore")
    y = df_proc[target_col].copy()
    X = df_proc.drop(columns=[target_col])
    # encode categorical features
    for col in X.select_dtypes(include=["object", "category", "bool"]).columns:
        X[col] = X[col].astype("category").cat.codes
    # handle datetime features by numeric conversion if present
    for col in X.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns:
        X[col] = X[col].astype("int64") // 10**9
    # replace infs/nans
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    # target handling
    if y.dtype == object or not pd.api.types.is_numeric_dtype(y):
        y_enc = LabelEncoder().fit_transform(y.astype(str))
    else:
        y_enc = y
    # downcast arrays
    X = X.astype(np.float32)
    if pd.api.types.is_numeric_dtype(y_enc):
        try:
            y_enc = y_enc.astype(np.float32)
        except Exception:
            pass
    return X, y_enc

# -------------------------
# AutoML Tab
# -------------------------
with tab[0]:
    st.header("AutoML (Classification & Regression)")
    st.write("Automatically detect problem, train several models with cross-validation, and display a leaderboard.")

    # Select target column
    target_col = st.selectbox("Select the target column (for AutoML)", options=df.columns)

    # allow user to exclude ID/time columns
    exclude_cols = st.multiselect("Exclude columns (IDs, timestamps)", options=df.columns.tolist(), default=[])

    # detect problem
    problem_hint = detect_problem_type(df[target_col])
    if problem_hint == "classification":
        problem_type = "classification"
    elif problem_hint == "regression":
        problem_type = "regression"
    else:
        problem_type = st.radio("Detected timeseries-like column. Treat as:", ("timeseries", "regression"))

    st.write(f"Detected problem type (heuristic): **{problem_type}**")

    if st.button("Run AutoML (train & CV)"):
        with st.spinner("Preprocessing..."):
            X, y = preprocess_Xy(df.drop(columns=exclude_cols), target_col)
            st.write("Data shapes:", X.shape, getattr(y, "shape", None))

        # choose models according to problem
        models = {}
        if problem_type == "classification":
            models["LogisticRegression"] = LogisticRegression(max_iter=1000)
            models["RandomForest"] = RandomForestClassifier(n_estimators=200, random_state=int(random_seed))
            if XGBOOST_AVAILABLE:
                models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=int(random_seed))
        else:
            models["LinearRegression"] = LinearRegression()
            models["RandomForestRegressor"] = RandomForestRegressor(n_estimators=200, random_state=int(random_seed))
            if XGBOOST_AVAILABLE:
                models["XGBRegressor"] = XGBRegressor(objective="reg:squarederror", random_state=int(random_seed))

        results = {}
        st.write("Running cross-validation (this may take some time)...")
        for name, model in models.items():
            with st.spinner(f"CV for {name}..."):
                try:
                    scoring = "accuracy" if problem_type == "classification" else "r2"
                    scores = cross_val_score(model, X, y, cv=max_cv_folds, scoring=scoring, n_jobs=-1)
                    results[name] = scores.mean()
                    st.write(f"{name}: mean CV {scoring} = {results[name]:.4f} (std {scores.std():.4f})")
                except Exception as e:
                    st.error(f"CV failed for {name}: {e}")

        if results:
            leaderboard = pd.DataFrame(list(results.items()), columns=["Model", "Score"]).sort_values("Score", ascending=False)
            st.write("### Leaderboard")
            st.dataframe(leaderboard)
            best_name = leaderboard.iloc[0]["Model"]
            st.success(f"Best model on CV: {best_name}")
            # train best on entire dataset
            best_model = None
            if best_name in models:
                best_model = models[best_name]
                st.info("Training best model on full dataset...")
                best_model.fit(X, y)
                # store artifact
                os.makedirs("models", exist_ok=True)
                joblib.dump(best_model, f"models/best_model_{best_name}.joblib")
                st.success(f"Saved best model as models/best_model_{best_name}.joblib")
        else:
            st.warning("No models returned results.")

# -------------------------
# Advanced ML Tab (gridsearch)
# -------------------------
with tab[1]:
    st.header("Advanced ML — Feature Engineering & Hyperparameter Tuning")
    st.write("You can prepare features and run simple GridSearch on a selected model.")

    adv_target = st.selectbox("Select target column (Advanced)", options=df.columns, key="adv_target")
    adv_exclude = st.multiselect("Exclude columns (IDs/time)", options=df.columns.tolist(), key="adv_exclude")
    adv_X, adv_y = None, None
    if st.button("Prepare data (Advanced)"):
        adv_X, adv_y = preprocess_Xy(df.drop(columns=adv_exclude), adv_target)
        st.write("Prepared shapes:", adv_X.shape, getattr(adv_y, "shape", None))

    model_type = st.selectbox("Which model to tune?", ["RandomForest", "XGBoost (if available)"])
    if model_type == "RandomForest":
        param_grid = {
            "n_estimators": st.multiselect("n_estimators options", [50, 100, 200, 400], default=[100,200]),
            "max_depth": st.multiselect("max_depth options", [5, 10, 15, 25, None], default=[10,15])
        }
        base_model = RandomForestClassifier(random_state=int(random_seed))
    else:
        if XGBOOST_AVAILABLE:
            param_grid = {
                "n_estimators": st.multiselect("n_estimators options", [50,100,200], default=[100]),
                "learning_rate": st.multiselect("learning_rate options", [0.01,0.05,0.1], default=[0.05])
            }
            base_model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=int(random_seed))
        else:
            st.warning("XGBoost not available.")
            param_grid = {}
            base_model = None

    if st.button("Run GridSearch") and adv_X is not None and base_model is not None:
        st.write("Running GridSearchCV (may take long)...")
        gs = GridSearchCV(base_model, param_grid, cv=3, scoring="accuracy" if detect_problem_type(df[adv_target])=="classification" else "r2", n_jobs=-1)
        gs.fit(adv_X, adv_y)
        st.write("Best params:", gs.best_params_)
        st.write("Best score:", gs.best_score_)
        os.makedirs("models", exist_ok=True)
        joblib.dump(gs.best_estimator_, f"models/grid_best.joblib")
        st.success("Saved grid search best estimator: models/grid_best.joblib")

# -------------------------
# Time Series Tab
# -------------------------
with tab[2]:
    st.header("Time Series Forecasting (ARIMA / Prophet / LSTM)")
    st.write("Upload or pick columns: time column and value column. Forecast horizon adjustable.")

    ts_time_col = st.selectbox("Select time column (datetime)", options=df.columns)
    ts_value_col = st.selectbox("Select value column (numeric)", options=df.columns.drop(ts_time_col))
    forecast_horizon = st.number_input("Forecast steps (periods)", min_value=1, value=30, step=1)

    # parse time column to datetime if possible
    try:
        df_ts = df[[ts_time_col, ts_value_col]].dropna().copy()
        df_ts[ts_time_col] = pd.to_datetime(df_ts[ts_time_col], errors="coerce")
        df_ts = df_ts.dropna(subset=[ts_time_col])
        df_ts = df_ts.sort_values(ts_time_col)
        st.write("Preview time series:")
        st.line_chart(df_ts.set_index(ts_time_col)[ts_value_col].astype(float))
    except Exception as e:
        st.error(f"Could not parse time series: {e}")
        df_ts = None

    if df_ts is not None and st.button("Run forecasts"):
        series = df_ts.set_index(ts_time_col)[ts_value_col].astype(float)

        # ARIMA via pmdarima
        if PMDARIMA_AVAILABLE:
            st.subheader("ARIMA (pmdarima auto_arima)")
            try:
                with st.spinner("Fitting ARIMA model (auto_arima)..."):
                    arima_model = pm.auto_arima(series, seasonal=False, stepwise=True, suppress_warnings=True)
                    arima_forecast = arima_model.predict(n_periods=forecast_horizon)
                    idx = pd.date_range(series.index[-1], periods=forecast_horizon+1, closed='right')
                    arima_df = pd.Series(arima_forecast, index=idx)
                    st.line_chart(pd.concat([series, arima_df]))
                    st.success("ARIMA forecast completed.")
            except Exception as e:
                st.error(f"ARIMA failed: {e}")
        else:
            st.info("pmdarima not installed — skip ARIMA.")

        # Prophet
        if PROPHET_AVAILABLE:
            st.subheader("Prophet")
            try:
                prophet_df = df_ts[[ts_time_col, ts_value_col]].rename(columns={ts_time_col:"ds", ts_value_col:"y"})
                m = Prophet()
                m.fit(prophet_df)
                future = m.make_future_dataframe(periods=forecast_horizon)
                fcst = m.predict(future)
                fig = m.plot(fcst)
                st.pyplot(fig)
                st.success("Prophet forecast completed.")
            except Exception as e:
                st.error(f"Prophet failed: {e}")
        else:
            st.info("Prophet not installed — skip Prophet.")

        # LSTM (simple)
        if TF_AVAILABLE:
            st.subheader("LSTM (Keras)")
            try:
                # Prepare supervised dataset with lag=1 (simple demo)
                values = series.values.astype("float32")
                # normalize
                from sklearn.preprocessing import MinMaxScaler
                scaler_ts = MinMaxScaler(feature_range=(0,1))
                values_scaled = scaler_ts.fit_transform(values.reshape(-1,1))
                # create sequences
                def create_seq(data, look_back=5):
                    Xs, ys = [], []
                    for i in range(len(data)-look_back):
                        Xs.append(data[i:(i+look_back), 0])
                        ys.append(data[i+look_back, 0])
                    return np.array(Xs), np.array(ys)
                look_back = st.slider("LSTM look-back steps", 1, 50, 5)
                Xs, ys = create_seq(values_scaled, look_back=look_back)
                Xs = Xs.reshape((Xs.shape[0], Xs.shape[1], 1))
                # train/test
                split_i = int(len(Xs)*0.8)
                X_train_ts, X_test_ts = Xs[:split_i], Xs[split_i:]
                y_train_ts, y_test_ts = ys[:split_i], ys[split_i:]
                model_lstm = Sequential([
                    LSTM(50, input_shape=(Xs.shape[1],1)),
                    Dense(1)
                ])
                model_lstm.compile(optimizer="adam", loss="mse")
                epochs = st.slider("LSTM epochs", 1, 100, 10)
                model_lstm.fit(X_train_ts, y_train_ts, epochs=epochs, batch_size=32, verbose=0)
                # forecast next steps (iterative)
                last_seq = values_scaled[-look_back:].reshape(1,look_back,1)
                preds = []
                current_seq = last_seq.copy()
                for _ in range(forecast_horizon):
                    p = model_lstm.predict(current_seq)[0,0]
                    preds.append(p)
                    # append and slide
                    current_seq = np.roll(current_seq, -1)
                    current_seq[0,-1,0] = p
                preds = scaler_ts.inverse_transform(np.array(preds).reshape(-1,1)).ravel()
                idx = pd.date_range(series.index[-1], periods=forecast_horizon+1, closed='right')
                lstm_df = pd.Series(preds, index=idx)
                st.line_chart(pd.concat([series, lstm_df]))
                st.success("LSTM forecast completed.")
            except Exception as e:
                st.error(f"LSTM failed: {e}")
        else:
            st.info("TensorFlow not installed — skip LSTM.")

# -------------------------
# Explainability Tab (SHAP)
# -------------------------
with tab[3]:
    st.header("Explainability (SHAP & Feature Importance)")
    st.write("If you trained a model earlier and saved it under models/, you can load it and inspect SHAP values.")

    model_files = []
    if os.path.exists("models"):
        model_files = [f for f in os.listdir("models") if f.endswith((".joblib", ".pkl", ".h5"))]
    chosen = st.selectbox("Choose saved model file (models/)", options=[""]+model_files)
    if chosen:
        st.write("Loading", chosen)
        try:
            if chosen.endswith(".h5") and TF_AVAILABLE:
                loaded_model = tf.keras.models.load_model(os.path.join("models", chosen))
                st.success("Keras model loaded.")
                model_for_shap = loaded_model
            else:
                loaded_model = joblib.load(os.path.join("models", chosen))
                st.success("Model loaded via joblib.")
                model_for_shap = loaded_model
        except Exception as e:
            st.error(f"Failed loading model: {e}")
            model_for_shap = None

        if model_for_shap is not None:
            show_shap = st.checkbox("Run SHAP explainability (sampleed)", value=False)
            if show_shap:
                if not SHAP_AVAILABLE:
                    st.error("SHAP not installed.")
                else:
                    # load a sample of the dataset (if exists)
                    try:
                        # re-use df: drop any non-numeric columns gracefully
                        X_all = df.select_dtypes(include=[np.number]).fillna(0)
                        sample_size = st.slider("SHAP sample size", 10, min(1000, len(X_all)), 200)
                        X_shap = X_all.sample(n=sample_size, random_state=42)
                        with st.spinner("Computing SHAP values..."):
                            if hasattr(model_for_shap, "feature_importances_"):
                                explainer = shap.TreeExplainer(model_for_shap)
                                shap_values = explainer.shap_values(X_shap)
                                # handle binary tree outputs
                                if isinstance(shap_values, list) and len(shap_values) == 2:
                                    sv = shap_values[1]
                                else:
                                    sv = shap_values
                                st.subheader("SHAP summary (beeswarm)")
                                fig = plt.figure()
                                shap.summary_plot(sv, X_shap, show=False)
                                st.pyplot(fig)
                            else:
                                # fallback kernel explainer (slow)
                                explainer = shap.KernelExplainer(lambda z: model_for_shap.predict_proba(z)[:,1], shap.kmeans(X_shap, 10))
                                shap_values = explainer.shap_values(X_shap, nsamples=50)
                                fig = plt.figure()
                                shap.summary_plot(shap_values, X_shap, show=False)
                                st.pyplot(fig)
                    except Exception as e:
                        st.error(f"SHAP failed: {e}")

# -------------------------
# Model Export Tab
# -------------------------
with tab[4]:
    st.header("Model Export / Download")
    st.write("Download or upload saved models in models/ directory.")

    # list saved models
    if os.path.exists("models"):
        files = os.listdir("models")
        st.write("Saved model files:", files)
    else:
        st.write("No models saved yet. Run AutoML to save best model.")

    # download chosen model
    chosen = st.selectbox("Choose a model file to download", options=[""] + (files if os.path.exists("models") else []))
    if chosen:
        with open(os.path.join("models", chosen), "rb") as f:
            btn = st.download_button(label="Download model", data=f, file_name=chosen)
    # allow uploading a model for later explainability
    st.write("Upload a model to models/ to use in Explainability tab:")
    up_model = st.file_uploader("Upload model (.joblib, .pkl, .h5)", type=["joblib", "pkl", "h5"])
    if up_model is not None:
        save_path = os.path.join("models", up_model.name)
        with open(save_path, "wb") as out:
            out.write(up_model.read())
        st.success(f"Saved model to {save_path}")

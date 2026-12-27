import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

st.set_page_config(page_title="Ce-ZIF-8 Wastewater Research", page_icon="🧪", layout="wide")

MAX_MB, MAX_ROWS = 5, 5000
TARGET = "Removal_Efficiency_%"
FINAL = "Final_Concentration_mg_L"
# column: (label, min, max, default)
INPUTS = {
    "Initial_Concentration_mg_L": ("Initial concentration (mg/L)", 0.01, 100000.0, 50.0),
    "pH": ("pH", 0.0, 14.0, 7.0),
    "Contact_Time_min": ("Contact time (min)", 0.0, 100000.0, 60.0),
    "Temperature_C": ("Temperature (°C)", 0.0, 100.0, 25.0),
    "Adsorbent_Dosage_g_L": ("Adsorbent dosage (g/L)", 0.001, 1000.0, 1.0),
    "Cerium_Loading_percent": ("Cerium loading (%)", 0.0, 100.0, 5.0),
}
FEATURES = list(INPUTS)


def input_form(prefix):
    cols = st.columns(2)
    values = {}
    for i, (name, (label, low, high, default)) in enumerate(INPUTS.items()):
        values[name] = cols[i % 2].number_input(label, low, high, default, key=f"{prefix}_{name}")
    return values


def clean_data(file):
    if file.size > MAX_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_MB} MB.")
    reader = pd.read_csv if file.name.lower().endswith(".csv") else pd.read_excel
    raw = reader(file, nrows=MAX_ROWS + 1)
    if len(raw) > MAX_ROWS:
        raise ValueError(f"The file has more than {MAX_ROWS} rows.")
    missing = [c for c in FEATURES + [FINAL] if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    # Keep only the required numeric columns (prevents Excel formula injection)
    df = raw[FEATURES + [FINAL]].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    for name, (_, low, high, _) in INPUTS.items():
        df = df[df[name].between(low, high)]
    df = df[(df[FINAL] >= 0) & (df[FINAL] <= df["Initial_Concentration_mg_L"])].copy()
    if df.empty:
        raise ValueError("No valid rows were found.")
    removed = df["Initial_Concentration_mg_L"] - df[FINAL]
    df[TARGET] = removed / df["Initial_Concentration_mg_L"] * 100
    df["qe_mg_g"] = removed / df["Adsorbent_Dosage_g_L"]
    return df.reset_index(drop=True), len(raw) - len(df)


def show_plot(x, y, xlabel, ylabel, kind="scatter"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    getattr(ax, kind)(x, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


st.title("🧪 Ce-Doped ZIF-8 Wastewater Treatment")
st.markdown("**Developed by Maheen Jamshaid**")
page = st.sidebar.radio("Section", ["Experimental Inputs", "Dataset Analysis", "AI/ML Prediction"])

if page == "Experimental Inputs":
    values = input_form("exp")
    final = st.number_input("Final concentration (mg/L)", 0.0, value=10.0)
    if st.button("Calculate"):
        initial = values["Initial_Concentration_mg_L"]
        if final > initial:
            st.error("Final concentration cannot be higher than initial concentration.")
        else:
            a, b = st.columns(2)
            a.metric("Removal efficiency", f"{(initial - final) / initial * 100:.2f}%")
            b.metric("Adsorption capacity (mg/g)", f"{(initial - final) / values['Adsorbent_Dosage_g_L']:.2f}")
            st.caption("This equals equilibrium capacity (qe) only if the final concentration is at equilibrium (Ce).")

elif page == "Dataset Analysis":
    template = pd.DataFrame(columns=FEATURES + [FINAL]).to_csv(index=False)
    st.download_button("Download CSV template", template, "template.csv", "text/csv")
    file = st.file_uploader("Experimental dataset", type=["csv", "xlsx"])
    skipped = 0
    if file:
        try:
            df, skipped = clean_data(file)
        except ValueError as e:
            st.session_state.pop("data", None)
            st.session_state.pop("model", None)
            st.error(str(e))
        except Exception:
            st.session_state.pop("data", None)
            st.session_state.pop("model", None)
            st.error("Could not read the file. Please upload a valid CSV or XLSX file.")
        else:
            # Remove the old model when the data changes
            old = st.session_state.get("data")
            if old is None or not old.equals(df):
                st.session_state.pop("model", None)
                st.session_state["data"] = df

    df = st.session_state.get("data")
    if df is not None:
        if skipped:
            st.warning(f"{skipped} invalid rows were skipped.")
        a, b, c = st.columns(3)
        a.metric("Samples", len(df))
        b.metric("Average removal", f"{df[TARGET].mean():.2f}%")
        c.metric("Maximum removal", f"{df[TARGET].max():.2f}%")
        st.dataframe(df)
        show_plot(range(1, len(df) + 1), df[TARGET], "Sample", "Removal (%)", "bar")
        cols = st.columns(2)
        for i, name in enumerate(FEATURES):
            with cols[i % 2]:
                show_plot(df[name], df[TARGET], INPUTS[name][0], "Removal (%)")
        st.download_button("Download results", df.to_csv(index=False), "Ce_ZIF8_results.csv", "text/csv")

else:
    df = st.session_state.get("data")
    if df is None:
        st.warning("Please upload your data in Dataset Analysis first.")
        st.stop()
    # Keep replicates in the same fold to avoid overly optimistic scores
    groups = df.groupby(FEATURES).ngroup()
    if len(df) < 10 or groups.nunique() < 5:
        st.warning("At least 10 samples and 5 different conditions are required.")
        st.stop()

    if st.button("Train model"):
        model = RandomForestRegressor(n_estimators=200, random_state=42)
        folds = GroupKFold(n_splits=5)
        pred = cross_val_predict(model, df[FEATURES], df[TARGET], groups=groups, cv=folds)
        st.session_state["scores"] = (
            r2_score(df[TARGET], pred),
            mean_absolute_error(df[TARGET], pred),
            np.sqrt(mean_squared_error(df[TARGET], pred)),
        )
        st.session_state["model"] = model.fit(df[FEATURES], df[TARGET])

    model = st.session_state.get("model")
    if model is not None:
        for col, label, score in zip(st.columns(3), ["R²", "MAE", "RMSE"], st.session_state["scores"]):
            col.metric(f"{label} (5-fold CV)", f"{score:.3f}")
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES))

        st.subheader("New prediction")
        values = input_form("pred")
        if st.button("Predict"):
            new = pd.DataFrame([values], columns=FEATURES)
            outside = [INPUTS[f][0] for f in FEATURES if not df[f].min() <= values[f] <= df[f].max()]
            st.metric("Predicted removal", f"{model.predict(new)[0]:.2f}%")
            if outside:
                st.warning("Outside the training data range, so do not rely on this: " + ", ".join(outside))
            st.caption("This is a model estimate, not an experimental result.")

st.divider()
st.caption("Ce-Doped ZIF-8 | Wastewater Treatment Research Dashboard | Developed by Maheen Jamshaid")
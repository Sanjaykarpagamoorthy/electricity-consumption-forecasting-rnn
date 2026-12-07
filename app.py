import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Electricity Consumption Forecasting", page_icon="⚡", layout="wide")

# Reproducibility
np.random.seed(42)
tf.keras.utils.set_random_seed(42)

st.title("⚡ Electricity Consumption Forecasting")
st.write(
    "Upload historical electricity readings, train a Simple Recurrent Neural Network (RNN), "
    "and forecast future consumption from the recent sequence of readings."
)

with st.sidebar:
    st.header("How to use")
    st.markdown(
        "1. Upload a CSV file.\n"
        "2. Select the date and consumption columns.\n"
        "3. Choose the sequence length and forecast horizon.\n"
        "4. Review model evaluation and future estimates."
    )
    st.caption("Use regularly spaced observations (for example, daily readings) for best results.")

uploaded_file = st.file_uploader("Upload electricity-consumption data (CSV)", type=["csv"])

st.subheader("Expected data format")
st.dataframe(
    pd.DataFrame({
        "Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "Consumption_kWh": [18.2, 19.1, 17.8],
    }),
    use_container_width=True,
    hide_index=True,
)
st.caption("These values are illustrative examples, not measured data.")

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")
        st.stop()

    if raw_df.empty or len(raw_df.columns) < 2:
        st.error("The CSV must contain at least a date column and a consumption column.")
        st.stop()

    st.subheader("Select your data columns")
    c1, c2 = st.columns(2)
    with c1:
        date_col = st.selectbox("Date/time column", raw_df.columns)
    with c2:
        numeric_candidates = [
            c for c in raw_df.columns
            if c != date_col and pd.to_numeric(raw_df[c], errors="coerce").notna().any()
        ]
        if not numeric_candidates:
            st.error("No numeric consumption column was found in this CSV.")
            st.stop()
        consumption_col = st.selectbox("Electricity consumption column", numeric_candidates)

    data = raw_df[[date_col, consumption_col]].copy()
    data.columns = ["Date", "Consumption_kWh"]
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Consumption_kWh"] = pd.to_numeric(data["Consumption_kWh"], errors="coerce")
    data = data.dropna().sort_values("Date")
    data = data.groupby("Date", as_index=False)["Consumption_kWh"].mean()

    if len(data) < 15:
        st.error(
            f"Only {len(data)} valid observations were found. Please provide at least 15 "
            "chronologically ordered observations for this RNN demonstration."
        )
        st.stop()

    values = data["Consumption_kWh"].to_numpy(dtype=np.float32).reshape(-1, 1)
    n = len(values)
    max_window = min(30, max(3, n // 3))
    default_window = min(7, max_window)
    col_a, col_b = st.columns(2)
    with col_a:
        window = st.slider("Sequence length (past observations)", 3, max_window, default_window)
    with col_b:
        horizon = st.number_input("Number of future observations to forecast", min_value=1, max_value=30, value=7)

    train_end = int(n * 0.8)
    if train_end <= window + 2 or n - train_end < 2:
        st.error("There is not enough data for this sequence length and chronological test split. Try a shorter sequence length or provide more observations.")
        st.stop()

    scaler = MinMaxScaler()
    scaler.fit(values[:train_end])
    scaled = scaler.transform(values).astype(np.float32)

    X_train, y_train, X_test, y_test, test_dates = [], [], [], [], []
    for target_idx in range(window, n):
        x_seq = scaled[target_idx - window:target_idx]
        if target_idx < train_end:
            X_train.append(x_seq)
            y_train.append(scaled[target_idx])
        else:
            X_test.append(x_seq)
            y_test.append(scaled[target_idx])
            test_dates.append(data["Date"].iloc[target_idx])

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    st.subheader("Dataset overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Valid observations", f"{n}")
    m2.metric("Training sequences", f"{len(X_train)}")
    m3.metric("Testing sequences", f"{len(X_test)}")
    st.dataframe(data.head(10), use_container_width=True, hide_index=True)

    with st.spinner("Training the Simple RNN model. This may take a little time..."):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(window, 1)),
            tf.keras.layers.SimpleRNN(32, activation="tanh"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss="mean_squared_error")
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="loss", patience=5, restore_best_weights=True
        )
        model.fit(
            X_train, y_train,
            epochs=40,
            batch_size=min(16, len(X_train)),
            verbose=0,
            callbacks=[early_stop],
        )
        test_pred_scaled = model.predict(X_test, verbose=0)
        test_pred = scaler.inverse_transform(test_pred_scaled).ravel()
        actual_test = scaler.inverse_transform(y_test).ravel()
        mae = mean_absolute_error(actual_test, test_pred)

    st.success("Simple RNN model trained successfully.")
    st.subheader("Model evaluation")
    st.metric("Mean Absolute Error (MAE)", f"{mae:.3f} kWh")
    st.caption("The final 20% of observations are held out chronologically for testing. MAE is reported in the original kWh units.")

    results = pd.DataFrame({
        "Date": test_dates,
        "Actual_kWh": actual_test,
        "Predicted_kWh": test_pred,
    })
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results["Date"], results["Actual_kWh"], marker="o", label="Actual")
    ax.plot(results["Date"], results["Predicted_kWh"], marker="o", label="RNN predicted")
    ax.set_title("Actual vs RNN-predicted electricity consumption")
    ax.set_xlabel("Date")
    ax.set_ylabel("Consumption (kWh)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Future consumption forecast")
    recent_sequence = scaled[-window:].reshape(1, window, 1).copy()
    future_scaled = []
    for _ in range(int(horizon)):
        next_scaled = model.predict(recent_sequence, verbose=0)[0, 0]
        future_scaled.append(next_scaled)
        recent_sequence = np.concatenate(
            [recent_sequence[:, 1:, :], np.array(next_scaled, dtype=np.float32).reshape(1, 1, 1)],
            axis=1,
        )

    future_values = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).ravel()
    last_date = data["Date"].iloc[-1]
    inferred_step = data["Date"].diff().dropna().median()
    if pd.isna(inferred_step) or inferred_step <= pd.Timedelta(0):
        inferred_step = pd.Timedelta(days=1)
    future_dates = [last_date + inferred_step * (i + 1) for i in range(int(horizon))]
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast_kWh": future_values,
    })
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    display_tail = min(30, n)
    ax2.plot(data["Date"].tail(display_tail), data["Consumption_kWh"].tail(display_tail),
             marker="o", label="Historical")
    ax2.plot(forecast_df["Date"], forecast_df["Forecast_kWh"],
             marker="o", linestyle="--", label="RNN forecast")
    ax2.set_title("Historical consumption and future RNN forecast")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Consumption (kWh)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.autofmt_xdate()
    st.pyplot(fig2)
    plt.close(fig2)

    st.download_button(
        "Download forecast as CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="electricity_rnn_forecast.csv",
        mime="text/csv",
    )

    st.info(
        "This is an educational forecasting demonstration. RNN performance depends on the "
        "amount, quality, and regularity of the uploaded historical data. Forecasts are estimates, "
        "not guaranteed future readings."
    )
else:
    st.info("Upload a CSV file to begin. It should contain a date/time column and a numeric electricity-consumption column (for example, kWh).")

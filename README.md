# Electricity Consumption Forecasting using a Simple RNN

A Streamlit application that trains a TensorFlow/Keras Simple Recurrent Neural Network (RNN) on historical electricity-consumption readings and forecasts future values.

## Features
- Upload a CSV containing a date/time column and a numeric consumption column.
- Select the relevant columns.
- Configure the number of past observations used by the RNN.
- Train a SimpleRNN model using TensorFlow/Keras.
- Evaluate on the final 20% of observations using chronological splitting and Mean Absolute Error (MAE).
- Visualize actual versus predicted test values.
- Forecast future observations and download the forecast as CSV.

## CSV format
The CSV should contain regularly spaced observations, such as daily readings.

```csv
Date,Consumption_kWh
2026-01-01,18.2
2026-01-02,19.1
2026-01-03,17.8
```

Provide at least 15 valid observations. More historical data is generally preferable.

## Run locally
Use Python 3.14 or another Python version supported by the installed TensorFlow release.

```bash
python -m venv .venv
```

Windows:
```cmd
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deployment
Deploy this repository using Streamlit Community Cloud. Set the main file path to `app.py`. Keep `requirements.txt` in the repository root.

## Model note
The application uses a univariate Simple RNN: the input is a window of previous consumption readings, and the model predicts the next reading. Future values are generated recursively. This is an educational baseline; results depend on the dataset and are not guaranteed.

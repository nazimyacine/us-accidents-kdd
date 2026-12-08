# %% [markdown]
# ## Query 3 (temporal): how many accidents next year? Monthly forecasting
#
# **Question.** How does the number of recorded accidents evolve month after month,
# and how many accidents can we expect in the next 12 months?
#
# **Method.**
# 1. We count the accidents of each calendar month. This gives a *time series*: one value per month.
#    We keep **January 2017 to January 2023** only, because the months outside this window show how the data
#    was *collected*, not how many accidents happened:
#    - 2016: the collection starts step by step (2 accidents in January 2016, 58 in February, about 3,500 by the summer);
#    - February and March 2023: one of the three traffic data sources (Source2) stops completely, so the counts
#      fall from about 10,000 to 3,555 and 1,897 accidents.
#    July and August 2020 are also low (about 2,300 instead of 5,500): it is a collection gap of the same kind.
#    We keep these two months to have a continuous series, but they make the models less precise.
# 2. We hide the last 12 months, train two forecasting models on the months before, and compare
#    their predictions with the real values of the hidden months (this is a *hold-out test*):
#    - **Seasonal naive** (baseline): "next January = last January". Any useful model must beat it.
#    - **Holt-Winters** (exponential smoothing): the forecast is built from a *level* (current value),
#      a *trend* (how fast it goes up or down) and a *seasonality* (the usual shape of a year, month by month).
#      Recent months weigh more than old months.
#    - **SARIMA**: a statistical model that predicts a month from the previous months and from the
#      same month one year before (seasonal part, period = 12 months).
# 3. The model with the smallest error is retrained on all the months and forecasts the next 12 months,
#    with a 95% interval.
#
# **Warning on interpretation.** The dataset counts accidents *reported by traffic APIs*. The number of
# sources changed over the years, so part of the trend reflects the data collection and not only road safety.
# The forecast must be read as "how many accidents this dataset would record", not the real number of accidents in the US.

# %%
import warnings                                                # to silence one harmless statsmodels message
from statsmodels.tools.sm_exceptions import EstimationWarning  # warning class raised by statsmodels
from statsmodels.tsa.holtwinters import ExponentialSmoothing   # Holt-Winters model
from statsmodels.tsa.statespace.sarimax import SARIMAX         # SARIMA model


# Function: monthly_accident_counts
# Goal: turn the accident table into a monthly time series (number of accidents per month)
# Input: df (pd.DataFrame, cleaned, with a datetime column Start_Time),
#        start and end (str "YYYY-MM", first and last month kept, see the markdown above for the choice)
# Output: pd.Series indexed by month start dates, values = number of accidents
def monthly_accident_counts(df, start="2017-01", end="2023-01"):
    # count accidents per calendar month ("MS" = month start)
    counts = df.set_index("Start_Time").resample("MS").size()
    # keep only the months where the data collection is stable
    counts = counts.loc[start:end]
    counts.index.freq = "MS"          # tell statsmodels the series is monthly
    counts.name = "accidents"
    return counts


# Function: forecast_error_metrics
# Goal: measure how far a forecast is from the real values
# Input: actual (pd.Series), predicted (pd.Series), same index
# Output: dict with MAE (mean absolute error, in accidents) and MAPE (mean absolute percentage error, in %)
def forecast_error_metrics(actual, predicted):
    errors = (actual - predicted).abs()                       # absolute error of each month
    mae = errors.mean()                                       # average error in number of accidents
    mape = (errors / actual.replace(0, np.nan)).mean() * 100  # average error in % of the real value
    return {"MAE": round(float(mae), 1), "MAPE (%)": round(float(mape), 1)}


# Function: fit_forecast_model
# Goal: train one forecasting model and predict the next months
# Input: train (pd.Series, monthly), model_name (str: "Seasonal naive", "Holt-Winters" or "SARIMA"),
#        steps (int, number of months to predict)
# Output: (pd.Series of predictions, pd.DataFrame with lower/upper 95% bounds or None)
def fit_forecast_model(train, model_name, steps):
    future_index = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")
    if model_name == "Seasonal naive":
        # repeat the values of the last 12 months
        last_year = train.iloc[-12:].to_numpy()
        values = np.resize(last_year, steps)
        return pd.Series(values, index=future_index), None
    if model_name == "Holt-Winters":
        # additive trend (damped so it does not explode) + additive yearly seasonality
        model = ExponentialSmoothing(train, trend="add", damped_trend=True,
                                     seasonal="add", seasonal_periods=12).fit()
        prediction = model.forecast(steps)
        # 95% interval from 500 simulated futures
        sims = model.simulate(steps, repetitions=500, error="add", random_state=RANDOM_STATE)
        bounds = pd.DataFrame({"lower": sims.quantile(0.025, axis=1),
                               "upper": sims.quantile(0.975, axis=1)}, index=future_index)
        return prediction, bounds
    if model_name == "SARIMA":
        # (1,1,1): uses last month and last error, on the month-to-month change
        # (0,1,1,12): same idea for the yearly seasonality
        # the default constraints (stationarity, invertibility) are kept: they keep the coefficients in a
        # stable range, and without them the optimization did not converge on our series
        with warnings.catch_warnings():
            # statsmodels may say that it replaces its starting values by zeros; the fit still converges
            warnings.simplefilter("ignore", EstimationWarning)
            model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False, maxiter=200)
        if not model.mle_retvals["converged"]:
            print("Warning: SARIMA did not converge")   # shown on purpose: a non converged model is not reliable
        result = model.get_forecast(steps)
        bounds = result.conf_int(alpha=0.05)
        bounds.columns = ["lower", "upper"]
        return result.predicted_mean, bounds
    raise ValueError(f"Unknown model: {model_name}")


# Function: evaluate_forecast_models
# Goal: compare the models on the last months, hidden during training (hold-out test)
# Input: series (pd.Series, monthly), test_size (int, number of hidden months)
# Output: pd.DataFrame, one row per model with MAE and MAPE, sorted from best to worst
def evaluate_forecast_models(series, test_size=12):
    train, test = series.iloc[:-test_size], series.iloc[-test_size:]   # chronological split, never shuffled
    rows = []
    for name in ["Seasonal naive", "Holt-Winters", "SARIMA"]:
        prediction, _ = fit_forecast_model(train, name, test_size)
        prediction.index = test.index
        rows.append({"Model": name, **forecast_error_metrics(test, prediction)})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


# Function: query_forecast
# Goal: Query 3, monthly accident counts and a forecast of the next months with the best model
# Input: df (pd.DataFrame, cleaned), horizon (int, months to forecast), test_size (int, months for the hold-out test),
#        start and end (str "YYYY-MM", study window passed to monthly_accident_counts)
# Output: (pd.DataFrame with Month, Actual, Forecast, Lower, Upper ; plotly Figure)
#         the model comparison table is stored in result.attrs["metrics"]
def query_forecast(df, horizon=12, test_size=12, start="2017-01", end="2023-01"):
    series = monthly_accident_counts(df, start, end)
    metrics = evaluate_forecast_models(series, test_size)
    best_model = metrics.loc[0, "Model"]                       # smallest MAE on the hidden months
    prediction, bounds = fit_forecast_model(series, best_model, horizon)  # retrain on all the months

    # one table with the past (Actual) and the future (Forecast + interval)
    history = pd.DataFrame({"Month": series.index, "Actual": series.to_numpy()})
    future = pd.DataFrame({"Month": prediction.index, "Forecast": prediction.round().to_numpy()})
    if bounds is not None:
        future["Lower"] = bounds["lower"].clip(lower=0).round().to_numpy()
        future["Upper"] = bounds["upper"].round().to_numpy()
    result = pd.concat([history, future], ignore_index=True)
    result.attrs["metrics"] = metrics
    result.attrs["best_model"] = best_model

    # figure: real values, forecast and its 95% interval
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["Month"], y=history["Actual"], name="Recorded accidents",
                             mode="lines", line=dict(color="#2a6fdb")))
    if bounds is not None:
        fig.add_trace(go.Scatter(x=list(future["Month"]) + list(future["Month"][::-1]),
                                 y=list(future["Upper"]) + list(future["Lower"][::-1]),
                                 fill="toself", fillcolor="rgba(230,120,30,0.2)", line=dict(width=0),
                                 name="95% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future["Month"], y=future["Forecast"], name=f"Forecast ({best_model})",
                             mode="lines", line=dict(color="#e6781e", dash="dash")))
    fig.update_layout(title=f"Monthly accidents and {horizon}-month forecast",
                      xaxis_title="Month", yaxis_title="Number of accidents (500k sample)",
                      hovermode="x unified", template="plotly_white")
    return result, fig


# %% [markdown]
# ### Indicators of Query 3
# - **Monthly accidents**: number of accidents of the sample whose start time falls in the month.
#   Read it as a trend, not as the real US total (the file is a 500,000-row sample of 7.7 million).
# - **MAE (mean absolute error)**: on the 12 hidden months, the average gap between the forecast and the real
#   value, in number of accidents. "MAE = 300" means the model is wrong by 300 accidents per month on average. Lower is better.
# - **MAPE (mean absolute percentage error)**: the same gap as a percentage of the real value.
#   "MAPE = 8%" means the forecast is about 8% off on average. It is easier to compare between datasets.
# - **Forecast**: expected number of accidents for each of the next months, from the model with the lowest MAE.
# - **95% interval**: the range in which the real value should fall 95 times out of 100 if the
#   future behaves like the past. A wide interval means an uncertain forecast.
#
# The interpretation of our results is written after the execution of `main()`.

# %%
if RUN_PART_TESTS:
    _q3_df, _q3_fig = query_forecast(get_test_data())
    print("Best model:", _q3_df.attrs["best_model"])
    display(_q3_df.attrs["metrics"])
    display(_q3_df.tail(14))

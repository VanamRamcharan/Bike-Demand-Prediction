# Bike demand prediction · Washington, DC
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bike-demand-prediction-hlnmczdchdswchfbsryvmj.streamlit.app/)
<img width="1322" height="975" alt="image" src="https://github.com/user-attachments/assets/52f57506-7ea7-4910-a806-193e0843cd90" />

How much better can we estimate daily Capital Bikeshare rentals than simply repeating yesterday’s count?

Across 145 evaluation days, linear regression reduced mean absolute error from **887 to 611 rentals per day**, a **31.15% improvement**. Adding recent rental history and day-to-day weather changes cut validation MAE by another 157 rentals per day compared with calendar and weather features alone. Once those features were in place, the three linear models performed almost identically.

[Explore the notebook](Linear_regression1.ipynb) · [View the Streamlit app code](app.py) · [Run locally](#run-locally) · [UCI dataset](https://doi.org/10.24432/C5W894)

## Try the app

The Streamlit app estimates total daily rentals across the system. It has two modes.

- **Historical data** lets you select a day, change the weather and compare the estimate with the recorded rental count. Try **August 9, 2012** with the original weather. The model estimates **7,211 rentals** against **7,286 observed**.
- **Custom date** lets you enter weather for the selected and previous days, yesterday’s rentals and the previous ten days’ average. Weather values use the normalized scale in `day.csv`. Dates after 2012 use the 2012 year setting, so treat these results as hypothetical scenarios.

## Historical evaluation

The evaluation period spans **August 9 through December 31, 2012**. Each method uses the same 145 dates. MAE measures the average absolute miss in rentals per day. RMSE gives more weight to large errors. Lower is better for both.

| Method | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Repeat yesterday’s rentals | 886.92 | 1,290.77 | 0.528 |
| Average the previous 10 days | 931.38 | 1,373.47 | 0.466 |
| **Linear regression** | **610.60** | **881.18** | **0.780** |

**Where the model struggled.** The five largest errors were all overestimates. On October 29, the model estimated 3,422 rentals when only 22 were recorded. A useful next experiment would test whether service disruption or severe weather alerts help identify unusually low-demand days.

## What improved the model?

I added one feature group at a time and evaluated each version of linear regression on the same five chronological validation windows.

| Cumulative feature set | Mean validation MAE ↓ |
| --- | ---: |
| Temperature alone | 1,873.07 |
| Calendar and weather, including squared temperature and humidity | 758.35 |
| Add yesterday’s rentals and the previous 10-day mean | 660.15 |
| Add daily changes in temperature, humidity and wind speed | 601.14 |
| Add a change in slope above 0.73 normalized temperature | **565.83** |

The final model uses **24 features**. The heat feature, `max(0, temp - 0.73)`, lets the temperature slope change on hotter days. I tested 80 combinations of rolling windows and heat thresholds using a common 14-day warm-up. The selected 10-day window recovered four additional training days for the final fit.

### Validation design

- **Time order.** The dataset contains 731 consecutive days. The first 586 form the development period. After the 10-day warm-up, 576 rows remain for fitting.
- **Expanding windows.** Each of five folds trains on earlier observations and evaluates the next 30 days. The model stays fixed during each fold. Observed rental history updates daily.
- **Leakage checks.** The target `cnt` equals `casual + registered`, so both components are excluded. Rental counts are shifted one day before computing the rolling average. The notebook also checks that dates are unique and consecutive.

### Seven models on the same inputs

These are mean validation scores from the notebook’s default configurations. The optional hyperparameter searches are separate.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Ridge | **565.79** | 732.41 | 0.438 |
| Linear regression | 565.83 | **732.40** | **0.439** |
| Lasso | 565.85 | 732.43 | 0.439 |
| Gradient boosting | 717.73 | 865.09 | 0.118 |
| XGBoost | 825.41 | 981.18 | −0.168 |
| Random forest | 923.89 | 1,096.40 | −0.417 |
| Decision tree | 1,485.68 | 1,736.23 | −2.525 |

Ridge led by just **0.043 rentals per day** in MAE. I kept ordinary linear regression for the app because it achieved nearly identical performance without requiring a scaling step.

## Run locally

Use Python 3.11 or 3.12. From the repository root, confirm that [app.py](app.py), [requirements.txt](requirements.txt), [day.csv](day.csv) and `bike_demand_model.joblib` are together. Only load a Joblib file from a trusted source.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically. Press **Ctrl+C** in the terminal to stop the server.

## Reproduce the analysis

1. Open [Linear_regression1.ipynb](Linear_regression1.ipynb) in Google Colab or Jupyter. Use the notebook’s installation cell for analysis dependencies, including Matplotlib and XGBoost. The app uses scikit-learn 1.6.1 for model compatibility.
2. Place `day.csv` beside the notebook or let the notebook download it from UCI. Run the cells in order. Set `RUN_SEARCHES = True` only if you want to repeat the optional model searches.
3. The notebook writes `artifacts/bike_demand_model.joblib` and verifies that reloading it reproduces all 145 evaluation predictions. To use the rebuilt model, copy the bundle beside `app.py`.
4. If you change any features, update the app’s input calculations too. The bundle stores the fitted estimator and ordered feature names. The app calculates the features.

## Scope and limitations

This is a historical simulation using recorded weather and rental counts through the previous day. The evaluation period was inspected during development, so the scores are exploratory. A prospective day-ahead evaluation would require archived weather forecasts, daily updates to rental history and a fresh evaluation period. The app does not fetch live data.

## Data and attribution

Hadi Fanaee-T (2013). [Bike Sharing](https://doi.org/10.24432/C5W894). UCI Machine Learning Repository. The daily data covers 2011–2012 and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook derives calendar, weather and rental-history features from the original daily records.

**Author** · Vanam Ram Charan

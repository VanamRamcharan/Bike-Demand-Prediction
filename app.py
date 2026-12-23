from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# 1. Read the model and the historical data from the app folder.
root = Path(__file__).resolve().parent
bundle = joblib.load(root / "bike_demand_model.joblib")
model, features = bundle["model"], bundle["features"]
df = pd.read_csv(root / "day.csv", parse_dates=["dteday"]).sort_values("dteday").reset_index(drop=True)

# 2. Build exactly the inputs used in the final notebook.
def make_inputs(data):
    X = pd.get_dummies(data[["yr", "holiday", "temp", "hum", "windspeed",
                            "season", "weathersit", "weekday"]],
                       columns=["season", "weathersit", "weekday"],
                       drop_first=True, dtype=int)
    X["temp_squared"] = data.temp ** 2
    X["hum_squared"] = data.hum ** 2
    X["lag_1"] = data.cnt.shift(1)
    X["rolling_10"] = data.cnt.shift(1).rolling(10).mean()
    X["temp_change"] = data.temp.diff()
    X["hum_change"] = data.hum.diff()
    X["wind_change"] = data.windspeed.diff()
    X["excess_heat"] = (data.temp - 0.73).clip(lower=0)
    return X[features]

from datetime import date

def custom_sample(day, season, holiday, weather, now, prev, lag, avg):
    t, h, w = now
    data = dict(yr=int(day.year >= 2012), holiday=int(holiday), temp=t, hum=h,
                windspeed=w, temp_squared=t*t, hum_squared=h*h, lag_1=lag,
                rolling_10=avg, temp_change=t-prev[0], hum_change=h-prev[1],
                wind_change=w-prev[2], excess_heat=max(0, t-0.73))
    for name, value, levels in [("season",season,range(2,5)),
                                ("weekday",day.isoweekday()%7,range(1,7)),
                                ("weathersit",weather,range(2,4))]:
        for k in levels:
            data[f"{name}_{k}"] = int(k == value)
    return pd.DataFrame([data])[features]

st.set_page_config(page_title="Bike demand lab", page_icon="🚲")
st.title("Bike demand lab")
mode = st.radio("Choose a mode", ["Historical data", "Custom date"], horizontal=True)
if mode == "Custom date":
    st.info("What-if estimate for Washington, DC. The model learned 2011–2012 demand. Later dates use the 2012 year setting. No live data is fetched.")
    day = st.date_input("Scenario date", value=date.today(), min_value=date(2011,1,1), max_value=date(2100,12,31))
    st.caption(day.strftime("%A, %d %B %Y"))
    labels = {1:"Clear or partly cloudy", 2:"Mist or clouds", 3:"Light rain or snow"}
    seasons = {1:"Winter",2:"Spring",3:"Summer",4:"Autumn"}
    with st.form(f"custom-{day}"):
        season = st.selectbox("Season", list(seasons), index=(day.month%12)//3, format_func=seasons.get)
        holiday = st.checkbox("Public holiday")
        weather = st.selectbox("Expected weather", list(labels), format_func=labels.get)
        st.caption("Example values below. Replace them with your own assumptions. Weather inputs use the same 0–1 scale as day.csv.")
        pair = []
        for column, title in zip(st.columns(2), ["Selected day","Previous day"]):
            with column:
                st.subheader(title)
                pair.append([st.slider(label,0.0,1.0,v,0.001,format="%.3f",key=title+label) for label,v in [("Temperature",0.55),("Humidity",0.60),("Wind speed",0.18)]])
        lag = st.number_input("Rentals on previous day", min_value=0, value=4500)
        avg = st.number_input("Average rentals over the previous 10 days, including yesterday", min_value=0.0, value=4200.0)
        submit = st.form_submit_button("Estimate rentals")
    if submit:
        if 10*avg < lag:
            st.error("The 10-day total cannot be smaller than yesterday’s count.")
            st.stop()
        sample = custom_sample(day,season,holiday,weather,*pair,lag,avg)
        pred = model.predict(sample)[0]
        if pred < 0:
            st.warning("The model returned a negative count. This scenario is outside its useful range.")
        else:
            st.metric("Estimated daily rentals",f"{pred:,.0f}")
        with st.expander("Inspect the model inputs"):
            st.dataframe(sample.T)
    st.stop()

st.write("Choose a Washington, DC rental day and explore alternative weather conditions.")
dates = df.dteday.dt.date
day = st.date_input("Historical date", value=dates.iloc[586], min_value=dates.iloc[10], max_value=dates.iloc[-1])
i = dates[dates == day].index[0]
row = df.loc[i]
st.caption("Training date · This day was used to fit the model." if i < 586 else "Test date · This day was held out during fitting.")
st.caption("Sliders use the normalized weather values from day.csv. Change the date to load another day's recorded values.")
with st.form(str(day)):
    values = {}
    for col, label in [("temp","Temperature"), ("hum","Humidity"), ("windspeed","Wind speed")]:
        values[col] = st.slider(label, 0.0, 1.0, float(row[col]), step=0.001, format="%.3f", key=f"{day}-{col}")
    labels = {1:"Clear or partly cloudy", 2:"Mist or clouds", 3:"Light rain or snow"}
    values["weathersit"] = st.selectbox("Weather", list(labels), index=int(row.weathersit)-1, format_func=labels.get)
    st.form_submit_button("Estimate rentals")

# 4. Predict the original day and the edited scenario.
original = make_inputs(df).loc[[i]]
scenario = df.copy()
for col, value in values.items():
    scenario.loc[i,col] = value
sample = make_inputs(scenario).loc[[i]]
prediction = model.predict(sample)[0]
reference = model.predict(original)[0]
a,b = st.columns(2)
a.metric("Scenario estimate", f"{prediction:,.0f}", f"{prediction-reference:+,.0f} vs recorded weather")
b.metric("Actual rentals on this date", f"{row.cnt:,.0f}")
st.caption(f"Estimate using recorded weather: {reference:,.0f} rentals. Actual demand is known only for the recorded conditions.")
if prediction < 0:
    st.warning("This linear model produced an impossible negative count. Try conditions closer to the recorded weather.")
with st.expander("Inspect the model inputs"):
    st.dataframe(sample.T.rename(columns={i:"Value"}))
st.subheader("Previous 10 days")
st.line_chart(df.iloc[i-10:i].set_index("dteday")["cnt"])
st.caption("Historical demonstration using recorded weather and past rental counts. Scenario differences are associations, not causal effects.")
st.markdown("Data by Hadi Fanaee-T · [UCI Bike Sharing](https://doi.org/10.24432/C5W894) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")

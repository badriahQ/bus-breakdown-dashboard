# Bus Breakdown Risk Dashboard

Analysis of 545,691 New York City bus incidents, with a Random Forest model that separates breakdowns from delays and an interactive dashboard of the results. Built by team Elite Minds for the Data Science for Logistics Hackathon 2026.

![Dashboard](dashboard.png)

## Results

Only 9.1% of the incidents are breakdowns, so a model that always answers "running late" would already be 90.91% accurate. Our model had to beat that and still catch the breakdowns.

| Metric | Result |
|---|---|
| Accuracy | 93.59% (majority-class baseline: 90.91%) |
| Breakdown recall | 77% |
| Breakdown precision | 62% |
| Breakdown F1-score | 69% |
| Macro F1-score | 83% |

**We tuned the model to catch more breakdowns.** Missing a breakdown costs more than a false alarm, so we lowered the decision threshold from 0.50 to 0.30. This finds more breakdowns in exchange for more false alarms.

## What the data shows

- Heavy traffic is the most common reason, with 341,972 incidents (62.7%).
- The share of breakdowns peaks in July (15.4%) and August (15.2%).
- Manhattan, the Bronx, and Brooklyn have the most incidents.

## Approach

1. **Cleaning:** removed unneeded columns, handled missing values, and standardized categories.
2. **Features:** extracted the hour, day of week, and month, and added a peak-hour flag.
3. **Model:** Random Forest with 100 trees and a maximum depth of 15, trained on 80% of the data and tested on 20%.
4. **Risk scores:** averaged the predicted probabilities per route and grouped routes into high, medium, and low risk.
5. **Dashboard:** HTML, CSS, JavaScript, and Chart.js.

## Limitations

- The recorded reason, such as heavy traffic or a flat tire, is the most important feature (46.7%). It is only known once an incident has happened, so the model classifies incidents and does not yet predict them in advance.
- The delay length is also recorded after the incident. The next step is to retrain using only information available before a trip, such as time, location, and weather.
- The dashboard shows fixed results from our analysis and is not connected to live data.

## Files

| File | Contents |
|---|---|
| `risk_intelligence_system.py` | Data preparation, model training, and route risk scores |
| `index.html` | Interactive dashboard (download it and open it in a browser) |
| `dashboard.png` | Screenshot of the dashboard |

## How to run

1. Download the dataset from NYC Open Data as `New_York_City_Bus_Breakdown_and_Delays.csv` and place it next to the script.
2. Install the libraries: `pip install pandas numpy scikit-learn`
3. Run `python risk_intelligence_system.py`

Results may differ slightly from the ones above if the dataset has been updated.

## Data

NYC Bus Breakdown and Delays, a public dataset from New York City.

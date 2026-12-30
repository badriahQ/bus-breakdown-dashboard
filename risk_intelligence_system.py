# ============================================================
# Risk Intelligence System
# NYC Bus Operations - Early Warning & Risk Scoring
# Elite Minds Team
# Updated: Threshold 0.3 for better Breakdown Recall
# ============================================================

import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)

print("=" * 60)
print("RISK INTELLIGENCE SYSTEM - Loading Data...")
print("=" * 60)

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv('New_York_City_Bus_Breakdown_and_Delays.csv')
print(f"Loaded {len(df):,} records")

# ============================================================
# 2. DATA PREPROCESSING
# ============================================================
print("\nPreprocessing...")

df = df.drop(['Busbreakdown_ID', 'Bus_No', 'Schools_Serviced',
              'Informed_On', 'Last_Updated_On'], axis=1)

df['Reason']       = df['Reason'].fillna('Unknown')
df['Boro']         = df['Boro'].fillna('Unknown')
df['Run_Type']     = df['Run_Type'].fillna('Unknown')
df['Route_Number'] = df['Route_Number'].fillna('Unknown')
df['How_Long_Delayed'] = df['How_Long_Delayed'].fillna('0')

def parse_delay(val):
    val = str(val).strip()
    if '-' in val:
        parts = val.replace(' minutes', '').split('-')
        try:
            return (int(parts[0]) + int(parts[1])) / 2
        except:
            return 0
    try:
        return float(val)
    except:
        return 0

df['Delay_Minutes'] = df['How_Long_Delayed'].apply(parse_delay)
df['Occurred_On']  = pd.to_datetime(df['Occurred_On'], errors='coerce')
df['Hour']         = df['Occurred_On'].dt.hour
df['DayOfWeek']    = df['Occurred_On'].dt.dayofweek
df['Month']        = df['Occurred_On'].dt.month
df['Is_Peak_Hour'] = df['Hour'].apply(lambda h: 1 if h in [7,8,9,15,16,17] else 0)
df['Target']       = (df['Breakdown_or_Running_Late'] == 'Breakdown').astype(int)

print(f"Preprocessing complete. Records: {len(df):,}")

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
print("\nFeature Engineering...")

le = LabelEncoder()
cat_cols = ['Run_Type', 'Reason', 'Boro', 'Bus_Company_Name',
            'Has_Contractor_Notified_Schools',
            'Has_Contractor_Notified_Parents',
            'Have_You_Alerted_OPT', 'School_Age_or_PreK']

for col in cat_cols:
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))

features = ['Run_Type_enc', 'Reason_enc', 'Boro_enc',
            'Has_Contractor_Notified_Schools_enc',
            'Has_Contractor_Notified_Parents_enc',
            'Have_You_Alerted_OPT_enc', 'School_Age_or_PreK_enc',
            'Number_Of_Students_On_The_Bus',
            'Hour', 'DayOfWeek', 'Month', 'Is_Peak_Hour', 'Delay_Minutes']

print(f"{len(features)} features ready")

# ============================================================
# 4. MODEL TRAINING
# ============================================================
print("\nTraining Random Forest Model...")

X = df[features].fillna(0)
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

baseline_acc = y_test.value_counts(normalize=True).max()

model = RandomForestClassifier(n_estimators=100, random_state=42,
                                n_jobs=-1, max_depth=15)
model.fit(X_train, y_train)

# ============================================================
# 5. THRESHOLD TUNING (0.3) - KEY IMPROVEMENT
# ============================================================
print("\nApplying Threshold Tuning (0.30)...")

y_proba = model.predict_proba(X_test)[:, 1]

THRESHOLD = 0.30
y_pred = (y_proba >= THRESHOLD).astype(int)

rf_acc = accuracy_score(y_test, y_pred)

def breakdown_metrics(pred):
    # Precision, recall and F1 (in %) for the Breakdown class
    return {
        'precision': round(precision_score(y_test, pred) * 100, 2),
        'recall'   : round(recall_score(y_test, pred) * 100, 2),
        'f1'       : round(f1_score(y_test, pred) * 100, 2),
    }

before = breakdown_metrics((y_proba >= 0.50).astype(int))  # default threshold
after  = breakdown_metrics(y_pred)                         # tuned threshold

print(f"\nResults:")
print(f"  Baseline Accuracy            : {baseline_acc:.2%}")
print(f"  Model Accuracy (threshold=0.3): {rf_acc:.2%}")
print(f"  Improvement over baseline    : +{rf_acc - baseline_acc:.2%}")

print("\nClassification Report (Threshold = 0.30):")
print(classification_report(y_test, y_pred,
      target_names=['Running Late', 'Breakdown']))

# ============================================================
# 6. RISK SCORING ENGINE
# ============================================================
print("\nBuilding Risk Scores per Route...")

df_test = X_test.copy()
df_test['breakdown_prob'] = y_proba
df_test['Route_Number']   = df.loc[X_test.index, 'Route_Number'].values
df_test['Boro']           = df.loc[X_test.index, 'Boro'].values
df_test['Reason']         = df.loc[X_test.index, 'Reason'].values
df_test['Hour']           = df.loc[X_test.index, 'Hour'].values
df_test['Is_Peak_Hour']   = df.loc[X_test.index, 'Is_Peak_Hour'].values
df_test['Delay_Minutes']  = df.loc[X_test.index, 'Delay_Minutes'].values

route_risk = df_test.groupby('Route_Number').agg(
    avg_risk       = ('breakdown_prob', 'mean'),
    max_risk       = ('breakdown_prob', 'max'),
    incident_count = ('breakdown_prob', 'count'),
    avg_delay      = ('Delay_Minutes', 'mean'),
    peak_incidents = ('Is_Peak_Hour', 'sum')
).reset_index()

route_risk = route_risk[route_risk['incident_count'] >= 5]

def risk_level(score):
    if score >= 0.35:   return 'HIGH'
    elif score >= 0.15: return 'MEDIUM'
    else:               return 'LOW'

route_risk['Risk_Level'] = route_risk['avg_risk'].apply(risk_level)
route_risk['Risk_Score'] = (route_risk['avg_risk'] * 100).round(1)

high_risk   = route_risk[route_risk['Risk_Level'] == 'HIGH']
medium_risk = route_risk[route_risk['Risk_Level'] == 'MEDIUM']
low_risk    = route_risk[route_risk['Risk_Level'] == 'LOW']

print(f"  HIGH risk routes  : {len(high_risk):,}")
print(f"  MEDIUM risk routes: {len(medium_risk):,}")
print(f"  LOW risk routes   : {len(low_risk):,}")

# ============================================================
# 7. OPERATIONAL RECOMMENDATIONS
# ============================================================
print("\nGenerating Operational Recommendations...")

def generate_recommendation(row):
    reason = str(row.get('Reason', ''))
    boro   = str(row.get('Boro', ''))
    peak   = row.get('Is_Peak_Hour', 0)
    prob   = row.get('breakdown_prob', 0)

    if 'Heavy Traffic' in reason and peak:
        return "Deploy backup buses during peak hours"
    elif 'Mechanical' in reason or "Won" in reason:
        return "Schedule immediate mechanical inspection"
    elif 'Flat Tire' in reason:
        return "Pre-position spare vehicles on this route"
    elif 'Weather' in reason:
        return "Issue weather advisory and add buffer time"
    elif prob >= THRESHOLD:
        return "Flag for supervisor review immediately"
    elif boro == 'Manhattan' and peak:
        return "Activate traffic coordination protocol"
    else:
        return "Monitor route closely during peak hours"

df_test['Recommendation'] = df_test.apply(generate_recommendation, axis=1)

# ============================================================
# 8. GENERATE ALERTS
# ============================================================
print("\nGenerating Early Warning Alerts...")

high_risk_incidents = df_test[df_test['breakdown_prob'] >= THRESHOLD].copy()
high_risk_incidents['Boro_name']   = df.loc[high_risk_incidents.index, 'Boro'].values
high_risk_incidents['Reason_name'] = df.loc[high_risk_incidents.index, 'Reason'].values

alerts = []
for _, row in high_risk_incidents.head(10).iterrows():
    alerts.append({
        'route'         : str(row['Route_Number']),
        'risk_score'    : round(row['breakdown_prob'] * 100, 1),
        'boro'          : row['Boro_name'],
        'reason'        : row['Reason_name'],
        'recommendation': row['Recommendation'],
        'peak_hour'     : bool(row['Is_Peak_Hour'])
    })

# ============================================================
# 9. EXPORT DASHBOARD DATA
# ============================================================
print("\nExporting dashboard data...")

top_routes  = route_risk.nlargest(20, 'avg_risk')[
    ['Route_Number','Risk_Score','Risk_Level',
     'incident_count','avg_delay','peak_incidents']
].to_dict(orient='records')

reason_data = [{'reason': k, 'count': int(v)}
               for k, v in df['Reason'].value_counts().head(8).items()]

boro_risk   = df_test.groupby('Boro')['breakdown_prob'].mean().reset_index()
boro_risk.columns = ['boro', 'avg_risk']
boro_risk['risk_pct'] = (boro_risk['avg_risk'] * 100).round(1)

hourly = df.groupby('Hour').agg(
    total=('Target','count'), breakdowns=('Target','sum')).reset_index()
hourly['breakdown_rate'] = (hourly['breakdowns']/hourly['total']*100).round(1)

summary = {
    'total_records'      : int(len(df)),
    'total_routes'       : int(route_risk['Route_Number'].nunique()),
    'high_risk_routes'   : int(len(high_risk)),
    'medium_risk_routes' : int(len(medium_risk)),
    'low_risk_routes'    : int(len(low_risk)),
    'model_accuracy'     : round(rf_acc * 100, 2),
    'baseline_accuracy'  : round(baseline_acc * 100, 2),
    'improvement'        : round((rf_acc - baseline_acc) * 100, 2),
    'threshold_used'     : THRESHOLD,
    'breakdown_recall'   : after['recall'],
    'breakdown_precision': after['precision'],
    'breakdown_f1'       : after['f1'],
}

dashboard_data = {
    'summary'    : summary,
    'alerts'     : alerts,
    'top_routes' : top_routes,
    'reason_data': reason_data,
    'boro_data'  : boro_risk.to_dict(orient='records'),
    'hourly_data': hourly.to_dict(orient='records'),
}

with open('dashboard_data.json', 'w') as f:
    json.dump(dashboard_data, f, indent=2)

print("Exported: dashboard_data.json")

print("\n" + "=" * 60)
print("RISK INTELLIGENCE SYSTEM - COMPLETE!")
print(f"  Threshold          : {THRESHOLD}")
print(f"  Model Accuracy     : {rf_acc:.2%}")
print(f"  Breakdown Recall   : {after['recall']}% (at 0.50: {before['recall']}%)")
print(f"  Breakdown Precision: {after['precision']}% (at 0.50: {before['precision']}%)")
print(f"  Breakdown F1       : {after['f1']}% (at 0.50: {before['f1']}%)")
print(f"  HIGH Risk Routes   : {len(high_risk)}")
print(f"  Alerts Generated   : {len(alerts)}")
print("=" * 60)

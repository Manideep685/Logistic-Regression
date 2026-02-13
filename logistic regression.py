import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# =========================
# Load dataset
# =========================
df = pd.read_csv("StudentPerformanceFactors.csv")

# =========================
# Encode ALL categorical columns
# =========================
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# =========================
# Define features & target
# =========================
features = [
    'Hours_Studied',
    'Attendance',
    'Parental_Involvement',
    'Access_to_Resources',
    'Extracurricular_Activities',
    'Sleep_Hours',
    'Previous_Scores',
    'Motivation_Level',
    'Gender',
    'Exam_Score'
]

X = df[features]
y = df['Internet_Access']

# =========================
# Sanity check (optional)
# =========================
print("\nFeature data types:\n")
print(X.dtypes)

# =========================
# Scale data
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# Train model
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# Evaluate model
# =========================
y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(conf_matrix, cmap='Blues')
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =========================
# User input prediction
# =========================
print("\n------ Predict Internet Access ------")

try:
    Hours_Studied = float(input("Hours Studied: "))
    Attendance = float(input("Attendance: "))
    Parental_Involvement = float(input("Parental Involvement (0=Low,1=Medium,2=High): "))
    Access_to_Resources = float(input("Access to Resources (0=Low,1=Medium,2=High): "))
    Extracurricular_Activities = int(input("Extracurricular Activities (0=No,1=Yes): "))
    Sleep_Hours = float(input("Sleep Hours: "))
    Previous_Scores = float(input("Previous Scores: "))
    Motivation_Level = float(input("Motivation Level (0=Low,1=Medium,2=High): "))
    Gender = int(input("Gender (0=Female,1=Male): "))
    Exam_Score = float(input("Exam Score: "))

    user_df = pd.DataFrame([[
        Hours_Studied, Attendance, Parental_Involvement,
        Access_to_Resources, Extracurricular_Activities,
        Sleep_Hours, Previous_Scores, Motivation_Level,
        Gender, Exam_Score
    ]], columns=features)

    user_scaled = scaler.transform(user_df)
    prediction = model.predict(user_scaled)[0]

    result = "Internet Access Available" if prediction == 1 else "No Internet Access"
    print("\nPrediction:", result)

except Exception as e:
    print("Error occurred:", e)

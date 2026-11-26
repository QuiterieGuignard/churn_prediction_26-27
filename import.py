import kagglehub

# Download latest version
path = kagglehub.competition_download('churn-prediction-26-27')

print("Path to competition files:", path)
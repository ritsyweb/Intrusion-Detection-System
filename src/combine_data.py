import os
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder_path = os.path.join(base_dir, "data", "MachineLearningCVE")

all_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]

df_list = []

for file in all_files:
    print(f"Loading {file}...")
    df = pd.read_csv(os.path.join(folder_path, file))
    df.columns = df.columns.str.strip()
    df_list.append(df)

combined_df = pd.concat(df_list, ignore_index=True)
combined_df.to_csv(os.path.join(base_dir, "data", "combined.csv"), index=False)

print("✅ All files combined successfully!")
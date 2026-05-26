import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    input_path = os.path.join(base_dir, "..", "dataset_raw", "dataset.csv")
    output_dir = os.path.join(base_dir, "dataset_preprocessing")
    output_path = os.path.join(output_dir, "dataset_preprocessed.csv")

    df = pd.read_csv(input_path)

    df_preprocessed = df.copy()
    df_preprocessed = df_preprocessed.drop_duplicates()

    if "target_name" in df_preprocessed.columns:
        df_preprocessed = df_preprocessed.drop(columns=["target_name"])

    X = df_preprocessed.drop(columns=["target"])
    y = df_preprocessed["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    df_final = X_scaled_df.copy()
    df_final["target"] = y.values

    os.makedirs(output_dir, exist_ok=True)
    df_final.to_csv(output_path, index=False)

    print("Preprocessing otomatis berhasil.")
    print("Dataset disimpan di:", output_path)
    print("Ukuran dataset:", df_final.shape)

if __name__ == "__main__":
    preprocess_data()

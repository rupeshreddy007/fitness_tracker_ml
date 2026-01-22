import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation
from sklearn.cluster import KMeans

# --------------------------------------------------------------
# Refactored build_features.py
# --------------------------------------------------------------

def main():
    # Setup paths
    project_dir = Path(__file__).resolve().parents[2]
    interim_data_path = project_dir / "data" / "interim"
    input_file = interim_data_path / "02_outliers_removed_chauvenets.pkl"
    output_file = interim_data_path / "03_data_features.pkl"

    if not input_file.exists():
        print(f"Input file not found: {input_file}")
        return

    print("Loading data...")
    df = pd.read_pickle(input_file)
    predictor_columns = list(df.columns[:6])

    # --------------------------------------------------------------
    # Dealing with missing values (imputation)
    # --------------------------------------------------------------
    print("Handling missing values...")
    for col in predictor_columns:
        df[col] = df[col].interpolate()

    # --------------------------------------------------------------
    # Calculating set duration
    # --------------------------------------------------------------
    print("Calculating durations...")
    for s in df["set"].unique():
        start = df[df["set"]==s].index[0]
        stop = df[df["set"] ==s].index[-1]
        duration = stop-start
        df.loc[(df["set"] ==s),"duration"]= duration.seconds
    
    # --------------------------------------------------------------
    # Butterworth lowpass filter
    # --------------------------------------------------------------
    print("Applying LowPass filter...")
    df_lowpass = df.copy()
    LowPass = LowPassFilter()
    fs = 1000/200
    cutoff = 1.2
    
    for col in predictor_columns:
        df_lowpass = LowPass.low_pass_filter(df_lowpass,col,fs,cutoff,order=5)
        df_lowpass[col]=df_lowpass[col + "_lowpass"]
        del df_lowpass[col + "_lowpass"]
        
    # --------------------------------------------------------------
    # Principal component analysis PCA
    # --------------------------------------------------------------
    print("Applying PCA...")
    df_pca = df_lowpass.copy()
    PCA = PrincipalComponentAnalysis()
    # Apply PCA with 3 components
    df_pca = PCA.apply_pca(df_pca, predictor_columns, 3)
    
    # --------------------------------------------------------------
    # Sum of squares attributes
    # --------------------------------------------------------------
    print("Calculating sum of squares...")
    df_squared = df_pca.copy()
    acc_r = df_squared["acc_x"] ** 2 + df_squared["acc_y"] ** 2 + df_squared["acc_z"] **2
    gyr_r = df_squared["gyr_x"] ** 2 + df_squared["gyr_y"] ** 2 + df_squared["gyr_z"] **2
    df_squared["acc_r"] = np.sqrt(acc_r)
    df_squared["gyr_r"] = np.sqrt(gyr_r)
    
    # --------------------------------------------------------------
    # Temporal abstraction
    # --------------------------------------------------------------
    print("Applying Temporal Abstraction...")
    df_temporal = df_squared.copy()  
    NumAbs = NumericalAbstraction()  
    
    # Update predictor columns to include square features
    predictor_columns = predictor_columns + ["acc_r", "gyr_r"]
    ws = int(1000 / 200)

    df_temporal_list = []  
    for s in df_temporal["set"].unique():  
        subset = df_temporal[df_temporal["set"] == s].copy()  
        for col in predictor_columns:  
            subset = NumAbs.abstract_numerical(subset, [col], ws, "mean")  
            subset = NumAbs.abstract_numerical(subset, [col], ws, "std")  
        df_temporal_list.append(subset)  
    
    df_temporal = pd.concat(df_temporal_list)

    # --------------------------------------------------------------
    # Frequency features
    # --------------------------------------------------------------
    print("Applying Frequency Abstraction...")
    df_freq = df_temporal.copy().reset_index()  
    FreqAbs = FourierTransformation()
    fs = int(1000 / 200)  
    ws = int(2800 / 200)  
    
    df_freq_list = []  
    for s in df_freq["set"].unique():  
        # print(f"Applying Fourier transformations to set {s}")  
        subset = df_freq[df_freq["set"] == s].reset_index(drop=True).copy()  
        subset = FreqAbs.abstract_frequency(subset, predictor_columns, ws, fs)  
        df_freq_list.append(subset)  
    
    df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)
    
    # --------------------------------------------------------------
    # Dealing with overlapping windows
    # --------------------------------------------------------------
    df_freq = df_freq.dropna()
    df_freq = df_freq.iloc[::2]
    
    # --------------------------------------------------------------
    # Clustering
    # --------------------------------------------------------------
    print("Applying Clustering...")
    df_cluster = df_freq.copy()
    cluster_columns = ["acc_x", "acc_y", "acc_z"]
    
    # Using k=5 as per original script analysis
    kmeans = KMeans(n_clusters=5, n_init=20, random_state=0)  
    subset = df_cluster[cluster_columns]  
    df_cluster["cluster"] = kmeans.fit_predict(subset)
    
    # --------------------------------------------------------------
    # Export dataset
    # --------------------------------------------------------------
    print(f"Saving features to {output_file}...")
    df_cluster.to_pickle(output_file)
    print("Done.")

if __name__ == "__main__":
    main()
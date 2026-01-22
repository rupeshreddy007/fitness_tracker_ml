import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

# --------------------------------------------------------------
# Refactored visualize.py
# --------------------------------------------------------------

def main():
    # Setup paths
    project_dir = Path(__file__).resolve().parents[2]
    interim_data_path = project_dir / "data" / "interim"
    figures_path = project_dir / "reports" / "figures"
    
    # Ensure directories exist
    figures_path.mkdir(parents=True, exist_ok=True)

    input_file = interim_data_path / "01_data_processed.pkl"

    if not input_file.exists():
        print(f"Input file not found: {input_file}")
        return

    print("Loading data...")
    df = pd.read_pickle(input_file)

    # --------------------------------------------------------------
    # Plot settings
    # --------------------------------------------------------------
    mpl.style.use("seaborn-v0_8-deep")
    mpl.rcParams["figure.figsize"] = (20, 5)
    mpl.rcParams["figure.dpi"] = 100

    # --------------------------------------------------------------
    # Plot all exercises
    # --------------------------------------------------------------
    print("Generating exercise plots...")
    
    # Plot full duration
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        fig, ax = plt.subplots()
        plt.plot(subset["acc_y"].reset_index(drop=True), label=label)
        plt.legend()
        plt.title(f"{label} - Full Duration")
        plt.savefig(figures_path / f"{label}_full.png")
        plt.close()
    
    # Plot first 100 samples
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        fig, ax = plt.subplots()
        plt.plot(subset[:100]["acc_y"].reset_index(drop=True), label=label)
        plt.legend()
        plt.title(f"{label} - First 100 Samples")
        plt.savefig(figures_path / f"{label}_short.png")
        plt.close()

    # --------------------------------------------------------------
    # Loop over all combinations and export for both sensors
    # --------------------------------------------------------------
    print("Generating combo plots...")
    labels = df["label"].unique()
    participants = df["participant"].unique()

    for label in labels:
        for participant in participants:
            combined_plot_df = (
                df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
            )
            
            if len(combined_plot_df) > 0:
                fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20,10))
                combined_plot_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
                combined_plot_df[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])

                ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
                ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
                ax[1].set_xlabel("samples")
                
                output_path = figures_path / f"{label.title()} ({participant}).png"
                plt.savefig(output_path)
                plt.close()
                print(f"Saved {output_path}")

    print("Done.")

if __name__ == "__main__":
    main()
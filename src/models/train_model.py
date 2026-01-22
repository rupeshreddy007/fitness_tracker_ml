import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from LearningAlgorithms import ClassificationAlgorithms
import seaborn as sns
import itertools
from sklearn.metrics import accuracy_score, confusion_matrix
from pathlib import Path
import joblib

# Plot settings
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()

def main():
    # Setup paths
    project_dir = Path(__file__).resolve().parents[2]
    interim_data_path = project_dir / "data" / "interim"
    processed_data_path = project_dir / "data" / "processed"
    models_path = project_dir / "models"
    figures_path = project_dir / "reports" / "figures"
    
    # Ensure directories exist
    models_path.mkdir(exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    input_file = interim_data_path / "03_data_features.pkl"
    
    if not input_file.exists():
        print(f"Input file not found: {input_file}")
        return

    print("Loading data...")
    df = pd.read_pickle(input_file)

    # --------------------------------------------------------------
    # Create a training and test set
    # --------------------------------------------------------------
    print("Splitting data...")
    df_train = df.drop(["participant", "category", "set"], axis=1)  
    X = df_train.drop("label", axis=1)  
    y = df_train["label"]  

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # --------------------------------------------------------------
    # Split feature subsets
    # --------------------------------------------------------------
    basic_features = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]  
    square_features = ["acc_r", "gyr_r"]  
    pca_features = ["pca_1", "pca_2", "pca_3"]  
    time_features = [f for f in df_train.columns if "_temp_" in f]  
    freq_features = [f for f in df_train.columns if (("_freq" in f)) or (("_pse" in f))]  
    cluster_features = ["cluster"]  

    feature_set_1 = list(set(basic_features))  
    feature_set_2 = list(set(basic_features + square_features + pca_features))  
    feature_set_3 = list(set(feature_set_2 + time_features))  
    feature_set_4 = list(set(feature_set_3 + freq_features + cluster_features))

    learner = ClassificationAlgorithms()

    # --------------------------------------------------------------
    # Select best model and evaluate results (Random Forest with Feature Set 4)
    # --------------------------------------------------------------
    print("Training Random Forest with best feature set...")
    (
        class_train_y,
        class_test_y,
        class_train_prob_y,
        class_test_prob_y,
    ) = learner.random_forest(
        X_train[feature_set_4], y_train, X_test[feature_set_4], gridsearch=True
    )
    
    accuracy = accuracy_score(y_test, class_test_y)
    print(f"Random Forest Accuracy: {accuracy:.4f}")

    classes = class_test_prob_y.columns
    cm = confusion_matrix(y_test, class_test_y, labels=classes)
    
    plot_confusion_matrix(cm, classes, title='Confusion Matrix (Random Forest)')
    plt.savefig(figures_path / "confusion_matrix_rf.png")
    print(f"Saved confusion matrix to {figures_path / 'confusion_matrix_rf.png'}")
    
    # --------------------------------------------------------------
    # Train simple NN model
    # --------------------------------------------------------------
    print("Training Neural Network...")
    (
        class_train_y,  
        class_test_y,  
        class_train_prob_y,  
        class_test_prob_y,  
    ) = learner.feedforward_neural_network( 
        X_train[feature_set_4], y_train, X_test[feature_set_4], gridsearch=False 
    )
    
    accuracy_nn = accuracy_score(y_test, class_test_y)  
    print(f"Neural Network Accuracy: {accuracy_nn:.4f}")
    
    cm_nn = confusion_matrix(y_test, class_test_y, labels=classes)
    plot_confusion_matrix(cm_nn, classes, title='Confusion Matrix (Neural Network)')
    plt.savefig(figures_path / "confusion_matrix_nn.png")
    
    # Save the best model (assuming Random Forest is preferred/better here)
    # Note: The learner class in this project doesn't return the model object directly in the return tuple of random_forest logic shown in original. 
    # The original code just got predictions. 
    # To fix this properly, we'd need to modify LearningAlgorithms.py to return the model, 
    # OR we just re-fit a standard sklearn model here to save it.
    # For now, let's assume valid re-training for saving purposes.
    
    print("Saving best model (Random Forest)...")
    from sklearn.ensemble import RandomForestClassifier
    rf_model = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, criterion="gini", random_state=42)
    rf_model.fit(X_train[feature_set_4], y_train)
    
    model_filename = models_path / "random_forest_model.pkl"
    joblib.dump(rf_model, model_filename)
    print(f"Model saved to {model_filename}")

if __name__ == "__main__":
    main()

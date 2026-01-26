import os
import argparse
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Decision Tree on the Iris dataset.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data for testing")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state
    )

    # Train Decision Tree
    model = DecisionTreeClassifier(random_state=args.random_state)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Decision Tree Accuracy: {accuracy:.2f}\n")

    # Classification report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    labels = iris.target_names

    # Create outputs folder if it doesn’t exist
    os.makedirs("outputs", exist_ok=True)

    # Plot and save confusion matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()
    print("Confusion matrix saved to outputs/confusion_matrix.png")

    # Save trained model + metadata
    model_bundle = {
        "model": model,
        "feature_names": iris.feature_names,
        "target_names": iris.target_names,
    }

    model_path = "outputs/decision_tree_model.joblib"
    joblib.dump(model_bundle, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()

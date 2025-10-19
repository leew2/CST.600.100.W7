from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_model(model, name, x_test, y_test):
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    conf_matrix = confusion_matrix(y_test, y_pred)
    eval = {
        "Model Name": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Confusion Matrix": conf_matrix,
    }
    print_results(eval)

    return eval

def print_results(eval):
    print("-"*50+f"\n{eval['Model Name']} Evaluation Results\n")
    for metric, value in eval.items():
        if metric == "Model Name":
            continue
        if metric == "Confusion Matrix":
            print(f"{metric}:\n {value}\n{value[0][0]} True Positives\n{value[0][1]} False Positives\n{value[1][0]} False Negatives\n{value[1][1]} True Negatives\n")
        else:
            print(f"{metric}: {value:.4f}")
    print(f"\n{eval['Model Name']} Evaluation Complete\n" + "-"*50)


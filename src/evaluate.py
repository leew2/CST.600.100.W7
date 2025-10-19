from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd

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
    return eval

def evaluation_comparison(eval):
    df = pd.DataFrame(eval)
    rotated = df.set_index('Model Name').T
    # manual comparison
    comparison = {"Base vs Bagging": {
                    "Accuracy":rotated["Decision Tree Classifier"]["Accuracy"]-rotated["Bagging Classifier"]["Accuracy"],
                    "Precision":rotated["Decision Tree Classifier"]["Precision"]-rotated["Bagging Classifier"]["Precision"],
                    "Recall":rotated["Decision Tree Classifier"]["Recall"]-rotated["Bagging Classifier"]["Recall"],
                    "F1 Score":rotated["Decision Tree Classifier"]["F1 Score"]-rotated["Bagging Classifier"]["F1 Score"],
                    "Confusion Matrix": [{"TP":rotated["Decision Tree Classifier"]["Confusion Matrix"][0][0]-rotated["Bagging Classifier"]["Confusion Matrix"][0][0],
                                       "FP":rotated["Decision Tree Classifier"]["Confusion Matrix"][0][1]-rotated["Bagging Classifier"]["Confusion Matrix"][0][1],},
                                       {"\nTN":rotated["Decision Tree Classifier"]["Confusion Matrix"][1][1]-rotated["Bagging Classifier"]["Confusion Matrix"][1][1],
                                       "FN":rotated["Decision Tree Classifier"]["Confusion Matrix"][1][0]-rotated["Bagging Classifier"]["Confusion Matrix"][1][0]}]
                    },
                    "Base vs Boosting": {
                    "Accuracy":rotated["Decision Tree Classifier"]["Accuracy"]-rotated["Boosting Classifier"]["Accuracy"],
                    "Precision":rotated["Decision Tree Classifier"]["Precision"]-rotated["Boosting Classifier"]["Precision"],
                    "Recall":rotated["Decision Tree Classifier"]["Recall"]-rotated["Boosting Classifier"]["Recall"],
                    "F1 Score":rotated["Decision Tree Classifier"]["F1 Score"]-rotated["Boosting Classifier"]["F1 Score"],
                    "Confusion Matrix": [{"TP":rotated["Decision Tree Classifier"]["Confusion Matrix"][0][0]-rotated["Boosting Classifier"]["Confusion Matrix"][0][0],
                                       "FP":rotated["Decision Tree Classifier"]["Confusion Matrix"][0][1]-rotated["Boosting Classifier"]["Confusion Matrix"][0][1],},
                                       {"TN":rotated["Decision Tree Classifier"]["Confusion Matrix"][1][1]-rotated["Boosting Classifier"]["Confusion Matrix"][1][1],
                                       "FN":rotated["Decision Tree Classifier"]["Confusion Matrix"][1][0]-rotated["Boosting Classifier"]["Confusion Matrix"][1][0]}]
                  },
                  "Bagging vs Boosting": {
                    "Accuracy":rotated["Bagging Classifier"]["Accuracy"]-rotated["Boosting Classifier"]["Accuracy"],
                    "Precision":rotated["Bagging Classifier"]["Precision"]-rotated["Boosting Classifier"]["Precision"],
                    "Recall":rotated["Bagging Classifier"]["Recall"]-rotated["Boosting Classifier"]["Recall"],
                    "F1 Score":rotated["Bagging Classifier"]["F1 Score"]-rotated["Boosting Classifier"]["F1 Score"],
                    "Confusion Matrix": [({"TP":rotated["Bagging Classifier"]["Confusion Matrix"][0][0]-rotated["Boosting Classifier"]["Confusion Matrix"][0][0],
                                       "FP":rotated["Bagging Classifier"]["Confusion Matrix"][0][1]-rotated["Boosting Classifier"]["Confusion Matrix"][0][1],}),
                                       {"TN":rotated["Bagging Classifier"]["Confusion Matrix"][1][1]-rotated["Boosting Classifier"]["Confusion Matrix"][1][1],
                                       "FN":rotated["Bagging Classifier"]["Confusion Matrix"][1][0]-rotated["Boosting Classifier"]["Confusion Matrix"][1][0]}]
                  }
    }
    comparison = pd.DataFrame(comparison)
    print(f"{df}\n{comparison}")
    return comparison

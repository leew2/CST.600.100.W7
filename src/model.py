from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from evaluate import evaluate_model

def model_handler(x_train, y_train, x_test, y_test):
    models = [base_model(), bagging_model(), boosting_model()]
    eval = []
    for model, name in models:
        model.fit(x_train, y_train)
        eval.append(evaluate_model(model, name, x_test, y_test))
    return eval

def base_model():
    name = "Decision Tree Classifier"
    model = DecisionTreeClassifier(criterion='gini', max_depth=None, random_state=42)
    return model, name

def bagging_model():
    name = "Bagging Classifier" 
    # use estimator=(base_model()[0]), estimator=base_model()[0] does not work
    model = BaggingClassifier(estimator=(base_model()[0]), n_estimators=50, random_state=42)
    return model, name

def boosting_model():
    name = "Boosting Classifier"
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    return model, name


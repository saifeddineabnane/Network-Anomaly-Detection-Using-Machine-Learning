from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def create_logistic_regression(random_state=42):
    """
    Initializes Logistic Regression Classifier.
    Using default L2 regularization with lbfgs solver and max_iter=1000.
    """
    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=random_state
    )


def create_random_forest(n_estimators=100, max_depth=16, random_state=42):
    """
    Initializes Random Forest Classifier.
    Using 100 trees, max_depth=16 to balance accuracy and generalization.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )

"""Model definitions and timed training."""
import time
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

RANDOM_STATE = 42


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def train_all(X_train, y_train):
    trained, times = {}, {}
    for name, model in get_models().items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        times[name] = time.perf_counter() - t0
        trained[name] = model
    return trained, times

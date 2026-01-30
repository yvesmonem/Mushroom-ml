from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def train_and_evaluate(X_train, X_test, y_train, y_test):
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    return clf

if __name__ == "__main__":
    import data_loader
    import preprocess
    df = data_loader.load_mushroom_data()
    X_train, X_test, y_train, y_test = preprocess.preprocess_data(df)
    train_and_evaluate(X_train, X_test, y_train, y_test) 
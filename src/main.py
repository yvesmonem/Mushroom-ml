import data_loader
import preprocess
from train import train_and_evaluate

if __name__ == "__main__":
    print("Loading data...")
    df = data_loader.load_mushroom_data()
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess.preprocess_data(df)
    print("Training and evaluating model...")
    clf = train_and_evaluate(X_train, X_test, y_train, y_test)
    print("Predicting on a test sample...")
    sample = X_test.iloc[0]
    prediction = clf.predict([sample])
    label = 'edible' if prediction[0] == 0 else 'poisonous'
    print(f"Predicted: {label}\nFeatures: {sample.to_dict()}") 
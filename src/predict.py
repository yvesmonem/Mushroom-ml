import data_loader
import preprocess
from train import train_and_evaluate

# For demonstration, use a sample from the test set
if __name__ == "__main__":
    df = data_loader.load_mushroom_data()
    X_train, X_test, y_train, y_test = preprocess.preprocess_data(df)
    clf = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Predict the first test sample
    sample = X_test.iloc[0]
    prediction = clf.predict([sample])
    label = 'edible' if prediction[0] == 0 else 'poisonous'
    print(f"Predicted: {label}\nFeatures: {sample.to_dict()}") 
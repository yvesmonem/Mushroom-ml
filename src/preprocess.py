from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    X = df.drop('class', axis=1)
    y = df['class']
    X = X.apply(LabelEncoder().fit_transform)
    y = LabelEncoder().fit_transform(y)
    return train_test_split(X, y, test_size=0.2, random_state=42)

def preprocess_sample(sample, feature_columns):
    # Create a LabelEncoder for each feature
    encoders = {}
    for column in feature_columns:
        encoders[column] = LabelEncoder()
    
    # Transform the sample using the same encoding as the training data
    sample_processed = sample.copy()
    for column in feature_columns:
        sample_processed[column] = encoders[column].fit_transform(sample_processed[column])
    
    return sample_processed

if __name__ == "__main__":
    import data_loader
    df = data_loader.load_mushroom_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print(X_train.shape, X_test.shape) 
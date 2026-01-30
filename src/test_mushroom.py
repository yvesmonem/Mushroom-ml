import data_loader
import preprocess
from train import train_and_evaluate
import pandas as pd

def create_mushroom_sample():
    # Feature descriptions
    features = {
        'cap-shape': ['bell', 'conical', 'convex', 'flat', 'knobbed', 'sunken'],
        'cap-surface': ['fibrous', 'grooves', 'scaly', 'smooth'],
        'cap-color': ['brown', 'buff', 'cinnamon', 'gray', 'green', 'pink', 'purple', 'red', 'white', 'yellow'],
        'bruises%3F': ['bruises', 'no'],
        'odor': ['almond', 'anise', 'creosote', 'fishy', 'foul', 'musty', 'none', 'pungent', 'spicy'],
        'gill-attachment': ['attached', 'descending', 'free', 'notched'],
        'gill-spacing': ['close', 'crowded', 'distant'],
        'gill-size': ['broad', 'narrow'],
        'gill-color': ['black', 'brown', 'buff', 'chocolate', 'gray', 'green', 'orange', 'pink', 'purple', 'red', 'white', 'yellow'],
        'stalk-shape': ['enlarging', 'tapering'],
        'stalk-root': ['bulbous', 'club', 'cup', 'equal', 'rhizomorphs', 'rooted', 'missing'],
        'stalk-surface-above-ring': ['fibrous', 'scaly', 'silky', 'smooth'],
        'stalk-surface-below-ring': ['fibrous', 'scaly', 'silky', 'smooth'],
        'stalk-color-above-ring': ['brown', 'buff', 'cinnamon', 'gray', 'orange', 'pink', 'red', 'white', 'yellow'],
        'stalk-color-below-ring': ['brown', 'buff', 'cinnamon', 'gray', 'orange', 'pink', 'red', 'white', 'yellow'],
        'veil-type': ['partial', 'universal'],
        'veil-color': ['brown', 'orange', 'white', 'yellow'],
        'ring-number': ['none', 'one', 'two'],
        'ring-type': ['cobwebby', 'evanescent', 'flaring', 'large', 'none', 'pendant', 'sheathing', 'zone'],
        'spore-print-color': ['black', 'brown', 'buff', 'chocolate', 'green', 'orange', 'purple', 'white', 'yellow'],
        'population': ['abundant', 'clustered', 'numerous', 'scattered', 'several', 'solitary'],
        'habitat': ['grasses', 'leaves', 'meadows', 'paths', 'urban', 'waste', 'woods']
    }
    
    sample = {}
    print("\nEnter mushroom characteristics:")
    for feature, options in features.items():
        print(f"\n{feature} options: {', '.join(options)}")
        value = input(f"Enter {feature}: ").lower()
        while value not in options:
            print(f"Invalid option. Please choose from: {', '.join(options)}")
            value = input(f"Enter {feature}: ").lower()
        sample[feature] = value
    
    return pd.DataFrame([sample])

if __name__ == "__main__":
    print("Loading and training model...")
    df = data_loader.load_mushroom_data()
    X_train, X_test, y_train, y_test = preprocess.preprocess_data(df)
    clf = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    print("\nEnter mushroom the 22 characteristics to test if it's edible or poisonous:")
    sample = create_mushroom_sample()
    
    # Preprocess the sample
    X_train, _, _, _ = preprocess.preprocess_data(df)
    sample_processed = preprocess.preprocess_sample(sample, X_train.columns)
    
    # Make prediction
    prediction = clf.predict(sample_processed)
    label = 'edible' if prediction[0] == 0 else 'poisonous'
    print(f"\nPrediction: The mushroom is {label}") 
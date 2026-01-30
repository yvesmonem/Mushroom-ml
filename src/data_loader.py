# Yves Monem 20222808
#Chris Obeid 20221198
#Joe Abou Nader 20220792

import openml
import pandas as pd

def load_mushroom_data():
    dataset = openml.datasets.get_dataset(24)
    df, *_ = dataset.get_data()
    return df

if __name__ == "__main__":
    df = load_mushroom_data()
    print(df.head()) 
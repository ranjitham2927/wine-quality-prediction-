import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path, sep=';')

    df.drop_duplicates(inplace=True)
    return df

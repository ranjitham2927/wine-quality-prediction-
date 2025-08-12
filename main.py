from src.preprocess import load_and_clean_data
from src.model import train_and_evaluate

df = load_and_clean_data("data/winequality-red.csv")
train_and_evaluate(df)

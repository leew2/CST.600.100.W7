from preprocess import preprocess_data
from evaluate import evaluation_comparison
import pandas as pd

def main():
    eval = preprocess_data()
    evaluation_comparison(eval)

if __name__ == "__main__":
    main()

from preprocess import preprocess_data
from evaluate import evaluation_comparison

def main():
    eval = preprocess_data()
    for i in range(len(eval)-1):
        for j in range(i+1, len(eval)):
            evaluation_comparison(eval[i], eval[j])

if __name__ == "__main__":
    main()

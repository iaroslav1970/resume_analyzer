# Code for visualizing LCS based on calculation data
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main(input_csv):
    df = pd.read_csv(input_csv)
    plt.figure(figsize=(8, 4))
    plt.bar(df['page'], df['lcs'], color='green')
    plt.title('LCS by pages')
    plt.xlabel('Page')
    plt.ylabel('LCS')
    plt.savefig('lcs.png')
    plt.close()
    print("LCS plot saved to lcs.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
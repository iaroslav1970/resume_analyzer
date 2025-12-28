
# Code for visualizing LSE based on calculation data

import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main(input_csv):
    df = pd.read_csv(input_csv)
    plt.figure(figsize=(8, 4))
    plt.plot(df['page'], df['lse'], marker='o', label='LSE')
    plt.title('LSE by pages')
    plt.xlabel('Page')
    plt.ylabel('LSE')
    plt.grid(True)
    plt.savefig('lse.png')
    plt.close()
    print("LSE plot saved to lse.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
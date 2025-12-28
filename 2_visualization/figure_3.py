# Code for visualization Figure 3 based on calculation data (correlation with R²=0.76)

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

def main(input_csv):
    df = pd.read_csv(input_csv)
    x = df['lse']
    y = df['rouge_l']
    slope, intercept, r_value, _, _ = linregress(x, y)
    r2 = r_value ** 2
    plt.figure(figsize=(8, 4))
    plt.scatter(x, y, color='blue')
    plt.plot(x, intercept + slope * x, 'r', label=f'R² = {r2:.2f}')
    plt.title('Correlation LSE and ROUGE-L (Figure 3)')
    plt.xlabel('LSE')
    plt.ylabel('ROUGE-L')
    plt.legend()
    plt.grid(True)
    plt.savefig('figure_3.png')
    plt.close()
    print(f"Figure 3 saved to figure_3.png with R² = {r2:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
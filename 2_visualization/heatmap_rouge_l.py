# Code for prompt heatmap based on calculated values ROUGE-L

import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def main(input_csv):
    df = pd.read_csv(input_csv)
    plt.figure(figsize=(8, 4))
    sns.heatmap(df[['rouge_l']].T, annot=True, cmap='YlGnBu', cbar=True)
    plt.title('Heatmap ROUGE-L по сторінках')
    plt.savefig('heatmap_rouge_l.png')
    plt.close()
    print("Heatmap saved to heatmap_rouge_l.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
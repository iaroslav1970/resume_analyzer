# Code analyzes the data 

import argparse
import pandas as pd
from scipy.stats import linregress, pearsonr

def main(input_csv):
    df = pd.read_csv(input_csv)
    # Кореляція LSE vs ROUGE-L
    r_lse_rouge, p_lse_rouge = pearsonr(df['lse'], df['rouge_l'])
    slope, intercept, r_value, p_value, std_err = linregress(df['lse'], df['rouge_l'])
    r2 = r_value ** 2

    # Інші кореляції (наприклад, BLEU vs ROUGE-L)
    r_bleu_rouge, p_bleu_rouge = pearsonr(df['bleu'], df['rouge_l'])

    print(f"LSE vs ROUGE-L: R² = {r2:.2f}, Pearson r = {r_lse_rouge:.2f}, p-value = {p_lse_rouge:.4f}")
    print(f"BLEU vs ROUGE-L: Pearson r = {r_bleu_rouge:.2f}, p-value = {p_bleu_rouge:.4f}")

    # Збереження результатів
    with open('analysis_results.txt', 'w') as f:
        f.write(f"R² for LSE/ROUGE-L: {r2:.2f}\n")
        f.write(f"Other correlations...\n")
    print("Analysis saved to analysis_results.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
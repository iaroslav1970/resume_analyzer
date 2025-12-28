# Code for visualiation BLEU/ROUGE-L on calculated values

import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main(input_csv):
    df = pd.read_csv(input_csv)
    plt.figure(figsize=(8, 4))
    plt.plot(df['page'], df['bleu'], label='BLEU', marker='s')
    plt.plot(df['page'], df['rouge_l'], label='ROUGE-L', marker='o')
    plt.title('BLEU та ROUGE-L by pages')
    plt.xlabel('Сторінка')
    plt.ylabel('Значення')
    plt.legend()
    plt.grid(True)
    plt.savefig('bleu_rouge_l.png')
    plt.close()
    print("BLEU/ROUGE-L plot saved to bleu_rouge_l.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to metrics.csv")
    args = parser.parse_args()
    main(args.input)
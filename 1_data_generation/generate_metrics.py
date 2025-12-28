
# Code for generating statistical data: ROUGE-1/L, BLEU, LCS, LSE з PDF

import argparse
import os
import re
import pandas as pd
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
import io
import base64
from openai import OpenAI
from rouge_score import rouge_scorer
import sacrebleu

def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

def calculate_lcs(ref_words, cand_words):
    dp = [[0] * (len(cand_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(cand_words) + 1):
            if ref_words[i-1] == cand_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[-1][-1]

def calculate_metrics(ref, cand):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    rouge = scorer.score(ref, cand)

    bleu = sacrebleu.sentence_bleu(cand, [ref]).score / 100

    words_ref = ref.split()
    words_cand = cand.split()
    lcs = calculate_lcs(words_ref, words_cand)
    lse = lcs / max(len(words_ref), len(words_cand), 1)

    return {
        'rouge1': rouge['rouge1'].fmeasure,
        'rouge_l': rouge['rougeL'].fmeasure,
        'bleu': bleu,
        'lcs': lcs,
        'lse': lse
    }

def main(pdf_path, api_key):
    results = []
    images = convert_from_path(pdf_path, dpi=300)
    client = OpenAI(api_key=api_key)

    for page_num, img in enumerate(images, 1):
        text_tess = pytesseract.image_to_string(img, lang='ukr+eng')

        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": "Extract all text from the image accurately."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_str}"}}
                ]}
            ],
            max_tokens=2000
        )
        text_gpt = response.choices[0].message.content.strip()

        text_tess_norm = normalize_text(text_tess)
        text_gpt_norm = normalize_text(text_gpt)

        metrics = calculate_metrics(text_tess_norm, text_gpt_norm)
        metrics['page'] = page_num
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv("metrics.csv", index=False)
    print("Metrics generated and saved to metrics.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--api_key", required=True, help="OpenAI API key")
    args = parser.parse_args()
    main(args.pdf, args.api_key)
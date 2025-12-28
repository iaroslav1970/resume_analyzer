# Additional functions for desktop applications (normalization, metrics)

import re
from rouge_score import rouge_scorer
import sacrebleu

def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

def calculate_metrics(ref, cand):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    rouge = scorer.score(ref, cand)

    bleu = sacrebleu.sentence_bleu(cand, [ref]).score / 100

    words_ref = ref.split()
    words_cand = cand.split()
    dp = [[0] * (len(words_cand) + 1) for _ in range(len(words_ref) + 1)]
    for i in range(1, len(words_ref) + 1):
        for j in range(1, len(words_cand) + 1):
            if words_ref[i-1] == words_cand[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[-1][-1]
    lse = lcs / max(len(words_ref), len(words_cand), 1)

    return {
        'rouge1': rouge['rouge1'].fmeasure,
        'rouge_l': rouge['rougeL'].fmeasure,
        'bleu': bleu,
        'lcs': lcs,
        'lse': lse
    }
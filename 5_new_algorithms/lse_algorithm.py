# new_algoritm LSE (Longest Similar Excerpt)

#Calculate LSE: LCS leingth / max(leingth to reference, candidate)
def lse_score(ref, cand):
    """
    Обчислює LSE: LCS довжина / max(довжина референсу, кандидата)
    """
    ref_words = ref.split()
    cand_words = cand.split()
    if not ref_words or not cand_words:
        return 0.0

    dp = [[0] * (len(cand_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(cand_words) + 1):
            if ref_words[i-1] == cand_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs_len = dp[-1][-1]
    return lcs_len / max(len(ref_words), len(cand_words))

# Приклад використання
if __name__ == "__main__":
    ref = "example reference text"
    cand = "example candidate text"
    print(f"LSE: {lse_score(ref, cand):.3f}")
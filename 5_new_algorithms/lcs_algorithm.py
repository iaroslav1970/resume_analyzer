# algorithm LCS (Longest Common Subsequence)

#  Calculate leingts LCS between two texts (in words)
def lcs_length(ref, cand):
    ref_words = ref.split()
    cand_words = cand.split()
    dp = [[0] * (len(cand_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(cand_words) + 1):
            if ref_words[i-1] == cand_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[-1][-1]

# Приклад використання
if __name__ == "__main__":
    ref = "example reference text"
    cand = "example candidate text"
    print(f"LCS length: {lcs_length(ref, cand)}")
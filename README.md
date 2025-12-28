# Supplementary Materials: OCR Comparison with Tesseract and GPT-4 Vision

This archive provides code and data for reproducing the results in the paper, including metric generation (ROUGE, BLEU, LCS, LSE), visualizations (LSE, LCS, Figure 3 with R²=0.76, heatmap, BLEU/ROUGE-L), analysis, and new algorithms.

## Requirements
- Python 3.8+
- Install dependencies: `pip install -r requirements.txt`
- Install Tesseract OCR[](https://github.com/tesseract-ocr/tesseract)
- OpenAI API key for GPT-4 Vision (set in code or via environment)

## Usage
1. Generate metrics: `python 1_data_generation/generate_metrics.py --pdf=3_input_data/sample_pdfs/test_doc1.pdf --api_key=sk-...`
   - Outputs: metrics.csv in current directory

2. Visualize LSE: `python 2_visualization/plot_lse.py --input=metrics.csv`
   - Outputs: lse.png

3. Similar for other visualizations (LCS, Figure 3, heatmap, BLEU/ROUGE-L).

4. Analyze data: `python 4_data_analysis/analyze_correlations.py --input=metrics.csv`

5. Run full desktop app: `python desktop_app/main.py`

## Input Data
Use sample PDFs in 3_input_data/. Replace with your own for reproduction.

## Expected Results
- R² ≈ 0.76 for LSE vs ROUGE-L correlation (depends on data).
- All plots match figures in the paper.

License: MIT
Contact: [your email]
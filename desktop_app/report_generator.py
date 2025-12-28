# Generate PDF reports with metrics/graphs

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table
from reportlab.lib.styles import getSampleStyleSheet
import os

def generate_report(df, run_dir, pdf_path):
    report_path = os.path.join(run_dir, 'final_report.pdf')
    doc = SimpleDocTemplate(report_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("OCR Analysis Report", styles['Title']))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"PDF: {os.path.basename(pdf_path)}", styles['Normal']))

    data = [['Стор.', 'ROUGE-1', 'ROUGE-L', 'BLEU', 'LCS', 'LSE']] + \
           df[['page', 'rouge1', 'rouge_l', 'bleu', 'lcs', 'lse']].round(3).values.tolist()
    table = Table(data)
    story.append(table)
    story.append(Spacer(1, 12))

    for img in ['lse.png', 'lcs.png', 'figure_3.png', 'heatmap_rouge_l.png', 'bleu_rouge.png']:
        full_path = os.path.join(run_dir, img)
        if os.path.exists(full_path):
            story.append(Image(full_path, width=400, height=200))
            story.append(Spacer(1, 12))

    doc.build(story)
    print(f"Report saved to {report_path}")
    return report_path


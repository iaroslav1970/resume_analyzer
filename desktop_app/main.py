# The main file of the desktop program on Tkinter (new version with GUI)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
from datetime import datetime
import re
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
from scipy.stats import linregress
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
import io
import base64
from openai import OpenAI
from rouge_score import rouge_scorer
import sacrebleu
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table
from reportlab.lib.styles import getSampleStyleSheet

class OCRComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Comparison OCR: Tesseract vs GPT-4 Vision")
        self.root.geometry("1000x800")

        self.pdf_path = tk.StringVar()
        self.api_key = tk.StringVar()
        self.output_dir = "results"
        self.results = []
        self.df = None

        self.setup_ui()

    def setup_ui(self):
        ttk.Label(self.root, text="Analyze OCR quality in PDF with metrics", font=("Arial", 14, "bold")).pack(pady=10)

        frame_pdf = ttk.Frame(self.root)
        frame_pdf.pack(fill="x", padx=20, pady=5)
        ttk.Label(frame_pdf, text="PDF-файл:").pack(side="left")
        ttk.Entry(frame_pdf, textvariable=self.pdf_path, width=60).pack(side="left", padx=10)
        ttk.Button(frame_pdf, text="Select", command=self.browse_pdf).pack(side="left")

        frame_key = ttk.Frame(self.root)
        frame_key.pack(fill="x", padx=20, pady=5)
        ttk.Label(frame_key, text="OpenAI API Key:").pack(side="left")
        ttk.Entry(frame_key, textvariable=self.api_key, show="*", width=50).pack(side="left", padx=10)

        ttk.Button(self.root, text="Run analysis", command=self.start_analysis).pack(pady=10)

        self.log_text = tk.Text(self.root, height=10, state='disabled')
        self.log_text.pack(fill="both", expand=True, padx=20, pady=10)

        self.canvas_frame = ttk.Frame(self.root)
        self.canvas_frame.pack(fill="both", expand=True, padx=20, pady=10)

    def log(self, message):
        self.log_text.config(state='normal')
        self.log_text.insert('end', message + '\n')
        self.log_text.see('end')
        self.log_text.config(state='disabled')
        self.root.update()

    def browse_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if path:
            self.pdf_path.set(path)

    def start_analysis(self):
        pdf_path = self.pdf_path.get()
        api_key = self.api_key.get()
        if not pdf_path or not api_key:
            messagebox.showwarning("Error", "Provide PDF and API key!")
            return

        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.output_dir, f"run_{timestamp}")
        os.makedirs(run_dir, exist_ok=True)

        try:
            self.log("Convert PDF to image...")
            images = convert_from_path(pdf_path, dpi=300)

            self.results = []
            client = OpenAI(api_key=api_key)

            for page_num, img in enumerate(images, 1):
                self.log(f"Page processing {page_num}/{len(images)}...")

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

                text_tess_norm = self.normalize_text(text_tess)
                text_gpt_norm = self.normalize_text(text_gpt)

                metrics = self.calculate_metrics(text_tess_norm, text_gpt_norm)
                metrics['page'] = page_num
                metrics['text_tesseract'] = text_tess[:200] + "..."
                metrics['text_gpt4v'] = text_gpt[:200] + "..."
                self.results.append(metrics)

                self.log(f"Page {page_num}: ROUGE-L={metrics['rouge_l']:.3f}, BLEU={metrics['bleu']:.3f}, LSE={metrics['lse']:.3f}, LCS={metrics['lcs']}")

            self.df = pd.DataFrame(self.results)
            csv_path = os.path.join(run_dir, "metrics.csv")
            self.df.to_csv(csv_path, index=False)

            self.log("Generation of visualizations...")
            self.generate_visualizations(run_dir)

            report_path = self.generate_report(run_dir, pdf_path)
            self.log(f"Done! Results in {run_dir}, звіт: {report_path}")
            messagebox.showinfo("Success", "Analysis complete!")

        except Exception as e:
            self.log(f"Error: {str(e)}")
            messagebox.showerror("Error", str(e))

    def normalize_text(self, text):
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def calculate_metrics(self, ref, cand):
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

    def generate_visualizations(self, run_dir):
        # LSE
        plt.figure(figsize=(8, 4))
        plt.plot(self.df['page'], self.df['lse'], marker='o', label='LSE')
        plt.title('LSE by pages')
        plt.savefig(os.path.join(run_dir, 'lse.png'))
        self.embed_plot(os.path.join(run_dir, 'lse.png'), self.canvas_frame, 0, 0)

        # LCS
        plt.figure(figsize=(8, 4))
        plt.bar(self.df['page'], self.df['lcs'], color='green')
        plt.title('LCS by pages')
        plt.savefig(os.path.join(run_dir, 'lcs.png'))
        self.embed_plot(os.path.join(run_dir, 'lcs.png'), self.canvas_frame, 0, 1)

        # Figure 3
        x, y = self.df['lse'], self.df['rouge_l']
        slope, intercept, r_value, _, _ = linregress(x, y)
        r2 = r_value ** 2
        plt.figure(figsize=(8, 4))
        plt.scatter(x, y, color='blue')
        plt.plot(x, intercept + slope * x, 'r', label=f'R² = {r2:.2f}')
        plt.title('Correlation LSE and ROUGE-L')
        plt.savefig(os.path.join(run_dir, 'figure_3.png'))
        self.embed_plot(os.path.join(run_dir, 'figure_3.png'), self.canvas_frame, 1, 0)

        # Heatmap ROUGE-L
        plt.figure(figsize=(8, 4))
        sns.heatmap(self.df[['rouge_l']].T, annot=True, cmap='YlGnBu')
        plt.title('Heatmap ROUGE-L')
        plt.savefig(os.path.join(run_dir, 'heatmap_rouge_l.png'))
        self.embed_plot(os.path.join(run_dir, 'heatmap_rouge_l.png'), self.canvas_frame, 1, 1)

        # BLEU/ROUGE-L
        plt.figure(figsize=(8, 4))
        plt.plot(self.df['page'], self.df['bleu'], label='BLEU')
        plt.plot(self.df['page'], self.df['rouge_l'], label='ROUGE-L')
        plt.title('BLEU та ROUGE-L by pages')
        plt.savefig(os.path.join(run_dir, 'bleu_rouge.png'))
        self.embed_plot(os.path.join(run_dir, 'bleu_rouge.png'), self.canvas_frame, 2, 0)

    def embed_plot(self, path, frame, row, col):
        fig = plt.figure(figsize=(4, 3))
        img = plt.imread(path)
        plt.imshow(img)
        plt.axis('off')
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().grid(row=row, column=col, padx=5, pady=5)
        plt.close(fig)

    def generate_report(self, run_dir, pdf_path):
        report_path = os.path.join(run_dir, 'final_report.pdf')
        doc = SimpleDocTemplate(report_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("OCR Analysis Report", styles['Title']))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"PDF: {os.path.basename(pdf_path)}", styles['Normal']))

        data = [['Стор.', 'ROUGE-1', 'ROUGE-L', 'BLEU', 'LCS', 'LSE']] + \
               self.df[['page', 'rouge1', 'rouge_l', 'bleu', 'lcs', 'lse']].values.tolist()
        table = Table(data)
        story.append(table)
        story.append(Spacer(1, 12))

        for img in ['lse.png', 'lcs.png', 'figure_3.png', 'heatmap_rouge_l.png', 'bleu_rouge.png']:
            story.append(Image(os.path.join(run_dir, img), width=400, height=200))
            story.append(Spacer(1, 12))

        doc.build(story)
        return report_path

if __name__ == "__main__":
    root = tk.Tk()
    app = OCRComparisonApp(root)
    root.mainloop()
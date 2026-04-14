# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 19:26:30 2026

@author: Superuser
"""

"""
SYSTEMATIC REVIEW PIPELINE: Generative AI in Agriculture
Author: Expert Assistant
Date: 2026-04-13
Features:
- PDF text extraction (fitz)
- Smart metadata auto‑filling using titles & abstracts
- Analysis: PRISMA, timeline, model distribution, research gaps
- Visualisations (PNG + HTML)
- Full report generation
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
import fitz  # PyMuPDF
from tqdm import tqdm

# Optional: for better text splitting (if installed)
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# For visualisations
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
BASE_DIR = Path(r"C:/Users/Superuser/Desktop/Systematic Review")
PDF_DIR = BASE_DIR / "pdfs"                # <-- put your PDFs here
OUTPUT_DIR = BASE_DIR / "output"
EXTRACTED_DIR = OUTPUT_DIR / "extracted_text"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Metadata file
METADATA_CSV = RESULTS_DIR / "metadata_filled.csv"

# Create directories
for d in [PDF_DIR, EXTRACTED_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 1. PDF TEXT EXTRACTION
# ----------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: Path) -> Tuple[str, dict]:
    """Extract full text and basic metadata from a PDF."""
    try:
        doc = fitz.open(pdf_path)
        text_parts = []
        meta = {
            'pages': len(doc),
            'title': '',
            'author': '',
            'year': None,
        }
        # Document metadata
        doc_meta = doc.metadata
        if doc_meta.get('title'):
            meta['title'] = doc_meta['title']
        if doc_meta.get('author'):
            meta['author'] = doc_meta['author']
        # Try to extract year from metadata
        if doc_meta.get('creationDate'):
            year_match = re.search(r'(\d{4})', doc_meta['creationDate'])
            if year_match:
                meta['year'] = int(year_match.group(1))

        # Extract text from all pages
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        full_text = ' '.join(text_parts).replace('\n', ' ').strip()

        # If year not found, search in first few pages
        if not meta['year']:
            year_match = re.search(r'\b(20[12][0-9])\b', full_text[:5000])
            if year_match:
                meta['year'] = int(year_match.group(1))

        return full_text, meta
    except Exception as e:
        print(f"❌ Error reading {pdf_path.name}: {e}")
        return "", {'error': str(e)}

def process_all_pdfs():
    """Extract text from all PDFs in PDF_DIR and save to EXTRACTED_DIR."""
    pdf_files = list(PDF_DIR.glob("*.pdf")) + list(PDF_DIR.glob("*.PDF"))
    if not pdf_files:
        print(f"❌ No PDF files found in {PDF_DIR}")
        sys.exit(1)

    print(f"\n📄 Found {len(pdf_files)} PDF files. Extracting text...")
    papers = {}          # paper_id -> full text
    metadata_dict = {}   # paper_id -> metadata

    for pdf_path in tqdm(pdf_files, desc="Extracting"):
        paper_id = pdf_path.stem
        text, meta = extract_text_from_pdf(pdf_path)
        if text and len(text) > 500:
            papers[paper_id] = text
            metadata_dict[paper_id] = meta
            # Save extracted text for later inspection
            with open(EXTRACTED_DIR / f"{paper_id}.txt", 'w', encoding='utf-8') as f:
                f.write(text)
        else:
            print(f"⚠️  Skipping {pdf_path.name} – insufficient text.")

    print(f"✅ Successfully extracted {len(papers)} papers.")
    return papers, metadata_dict

# ----------------------------------------------------------------------
# 2. SMART METADATA AUTO‑FILLING (rule‑based, using titles & abstracts)
# ----------------------------------------------------------------------
def extract_abstract(text: str, max_len=800) -> str:
    """Extract abstract from paper text (first 800 chars after 'abstract')."""
    text_lower = text.lower()
    patterns = [
        r'abstract\s*\n(.{100,800}?)(?:\n\n|\n1\.|\nintroduction)',
        r'Abstract\n(.{100,800}?)\n(?:Introduction|1\.)',
        r'ABSTRACT\s*\n(.{100,800}?)\n\s*\n',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            abstract = m.group(1).strip().replace('\n', ' ')
            return abstract[:max_len]
    # Fallback: first 800 chars
    return text[:800].replace('\n', ' ')

def detect_generative_ai_type(title: str, abstract: str) -> str:
    """Return 'text', 'video', 'both', or 'other'."""
    text = f"{title} {abstract}".lower()
    text_keywords = ['llm', 'language model', 'gpt', 'bert', 'transformer', 'text generation',
                     'chatbot', 'nlp', 'question answering', 'rag', 'fine-tuned']
    video_keywords = ['video generation', 'text-to-video', 'diffusion model', 'dall-e',
                      'stable diffusion', 'midjourney', 'image generation', 'gan',
                      'sora', 'video diffusion', 'image-to-image']
    has_text = any(kw in text for kw in text_keywords)
    has_video = any(kw in text for kw in video_keywords)
    if has_text and has_video:
        return 'both'
    elif has_text:
        return 'text'
    elif has_video:
        return 'video'
    else:
        return 'other'

def detect_primary_model(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    models = {
        'GPT-4': ['gpt-4', 'gpt4'],
        'GPT-3.5': ['gpt-3.5', 'gpt3.5'],
        'ChatGPT': ['chatgpt', 'chat gpt'],
        'BERT': ['bert'],
        'RoBERTa': ['roberta'],
        'LLaMA': ['llama', 'llama 2'],
        'Claude': ['claude'],
        'Stable Diffusion': ['stable diffusion'],
        'DALL-E': ['dall-e', 'dalle'],
        'Midjourney': ['midjourney'],
        'GAN': ['gan ', 'generative adversarial network'],
        'VAE': ['vae', 'variational autoencoder'],
        'Diffusion Model': ['diffusion model'],
        'Vision Transformer': ['vision transformer', 'vit'],
        'YOLO': ['yolo'],
        'CNN': ['convolutional neural network', 'cnn'],
        'RNN/LSTM': ['rnn', 'lstm', 'gru'],
        'Transformer': ['transformer (?!vision)'],  # avoid double counting
    }
    found = []
    for name, kws in models.items():
        if any(kw in text for kw in kws):
            found.append(name)
    if found:
        return '; '.join(found[:3])
    return 'Not specified'

def detect_agricultural_application(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    apps = {
        'Crop disease detection': ['disease detection', 'disease diagnosis', 'plant disease', 'pathogen'],
        'Yield prediction': ['yield prediction', 'yield estimation', 'crop yield'],
        'Pest management': ['pest', 'insect', 'pest management'],
        'Weed detection': ['weed', 'weed detection'],
        'Irrigation management': ['irrigation', 'water management', 'soil moisture'],
        'Soil analysis': ['soil analysis', 'soil health', 'nutrient'],
        'Weather forecasting': ['weather', 'climate', 'meteorological'],
        'Precision agriculture': ['precision agriculture', 'precision farming', 'smart farming'],
        'Farm advisory': ['advisory', 'decision support', 'recommendation'],
        'Crop monitoring': ['crop monitoring', 'plant monitoring', 'phenotyping'],
        'Livestock management': ['livestock', 'animal', 'cattle'],
        'Crop recommendation': ['crop recommendation', 'variety selection'],
    }
    found = []
    for app, kws in apps.items():
        if any(kw in text for kw in kws):
            found.append(app)
    if found:
        return '; '.join(found[:2])
    return 'General agricultural application'

def detect_data_sources(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    sources = {
        'Satellite imagery': ['satellite', 'remote sensing', 'sentinel', 'landsat'],
        'Drone/UAV imagery': ['drone', 'uav', 'aerial'],
        'Sensor data': ['sensor', 'iot', 'wireless sensor'],
        'Weather data': ['weather', 'meteorological', 'climate data'],
        'Soil data': ['soil data', 'soil sensor'],
        'Field observations': ['field observation', 'field trial', 'on-farm'],
        'Images': ['image', 'photograph', 'picture', 'rgb'],
        'Scientific literature': ['literature', 'research paper', 'publication'],
        'Expert knowledge': ['expert', 'agronomist'],
    }
    found = []
    for src, kws in sources.items():
        if any(kw in text for kw in kws):
            found.append(src)
    if found:
        return '; '.join(found[:3])
    return 'Not specified'

def detect_validation_method(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    methods = {
        'Field trials': ['field trial', 'field test', 'field experiment', 'on-farm'],
        'Expert review': ['expert review', 'expert evaluation', 'agronomist'],
        'Cross-validation': ['cross-validation', 'k-fold', 'validation set'],
        'Accuracy metrics': ['accuracy', 'precision', 'recall', 'f1-score', 'rmse', 'mae'],
        'User study': ['user study', 'farmer feedback', 'survey'],
        'Comparison with ground truth': ['ground truth', 'reference data', 'benchmark'],
        'Simulation': ['simulation', 'simulated'],
    }
    found = []
    for meth, kws in methods.items():
        if any(kw in text for kw in kws):
            found.append(meth)
    if found:
        return '; '.join(found[:2])
    return 'Not specified'

def auto_fill_metadata(papers: Dict[str, str], metadata_dict: Dict) -> pd.DataFrame:
    """Create a DataFrame with auto‑filled metadata for each paper."""
    records = []
    for paper_id, text in tqdm(papers.items(), desc="Auto‑filling metadata"):
        # Get title from metadata or from first line of text
        title = metadata_dict.get(paper_id, {}).get('title', '')
        if not title:
            # try first line of text
            first_line = text.split('\n')[0][:200]
            title = first_line.strip()
        # Extract abstract
        abstract = extract_abstract(text)
        year = metadata_dict.get(paper_id, {}).get('year')
        # Auto‑detect fields
        ai_type = detect_generative_ai_type(title, abstract)
        primary_model = detect_primary_model(title, abstract)
        ag_app = detect_agricultural_application(title, abstract)
        data_sources = detect_data_sources(title, abstract)
        validation = detect_validation_method(title, abstract)

        record = {
            'article_id': paper_id,
            'title': title,
            'authors': metadata_dict.get(paper_id, {}).get('author', ''),
            'year': year if year else '',
            'journal_conference': '',
            'publication_type': '',
            'doi': '',
            'database_source': 'PDF extraction',
            'generative_ai_type': ai_type,
            'primary_model': primary_model,
            'agricultural_application': ag_app,
            'data_sources_used': data_sources,
            'validation_method': validation,
            'key_findings': abstract[:1000],
            'limitations': 'Not extracted',
            'relevance_score': 3,   # default medium, can be updated manually
            'inclusion_status': 'include',
            'exclusion_reason': '',
            'notes': ''
        }
        records.append(record)

    df = pd.DataFrame(records)
    return df

# ----------------------------------------------------------------------
# 3. ANALYSIS ENGINE
# ----------------------------------------------------------------------
class ReviewAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.included = df[df['inclusion_status'] == 'include']

    def summary_stats(self) -> dict:
        return {
            'total_papers': len(self.df),
            'included': len(self.included),
            'excluded': len(self.df) - len(self.included),
            'text_only': len(self.included[self.included['generative_ai_type'] == 'text']),
            'video_only': len(self.included[self.included['generative_ai_type'] == 'video']),
            'both': len(self.included[self.included['generative_ai_type'] == 'both']),
            'other': len(self.included[self.included['generative_ai_type'] == 'other']),
        }

    def model_usage(self) -> pd.Series:
        all_models = []
        for models in self.included['primary_model'].dropna():
            if models == 'Not specified':
                continue
            for m in models.split(';'):
                all_models.append(m.strip())
        return pd.Series(Counter(all_models)).sort_values(ascending=False)

    def application_freq(self) -> pd.Series:
        all_apps = []
        for apps in self.included['agricultural_application'].dropna():
            for a in apps.split(';'):
                all_apps.append(a.strip())
        return pd.Series(Counter(all_apps)).sort_values(ascending=False)

    def publication_years(self) -> pd.Series:
        years = pd.to_numeric(self.included['year'], errors='coerce').dropna().astype(int)
        return years.value_counts().sort_index()

    def research_gaps(self) -> dict:
        gaps = {
            'limited_empirical_validation': 0,
            'lack_biological_constraints': 0,
            'no_integration_crop_models': 0,
            'limited_human_centered_eval': 0,
        }
        for _, row in self.included.iterrows():
            val = str(row['validation_method']).lower()
            findings = str(row['key_findings']).lower()
            if 'field' not in val and 'trial' not in val and 'empirical' not in val:
                gaps['limited_empirical_validation'] += 1
            if 'biological' not in findings and 'physiological' not in findings:
                gaps['lack_biological_constraints'] += 1
            if 'dssat' not in findings and 'apsim' not in findings and 'crop model' not in findings:
                gaps['no_integration_crop_models'] += 1
            if 'user' not in val and 'farmer' not in val and 'expert' not in val:
                gaps['limited_human_centered_eval'] += 1
        total = len(self.included)
        return {k: {'count': v, 'percent': (v/total)*100 if total else 0} for k, v in gaps.items()}

# ----------------------------------------------------------------------
# 4. VISUALISATIONS
# ----------------------------------------------------------------------
def create_visualisations(analyzer: ReviewAnalyzer, stats: dict):
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)

    # 1. PRISMA flow diagram
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('off')
    total = stats['total_papers']
    excluded = stats['excluded']
    included = stats['included']
    boxes = [
        {'text': f'Records identified\n(n = {total})', 'pos': (0.5, 0.9)},
        {'text': f'Records screened\n(n = {total})', 'pos': (0.5, 0.7)},
        {'text': f'Excluded\n(n = {excluded})', 'pos': (0.85, 0.7), 'color': 'lightcoral'},
        {'text': f'Studies included\n(n = {included})', 'pos': (0.5, 0.5), 'color': 'lightgreen'},
    ]
    for box in boxes:
        color = box.get('color', 'lightblue')
        bbox = dict(boxstyle='round,pad=0.5', facecolor=color, edgecolor='black', linewidth=2)
        ax.text(box['pos'][0], box['pos'][1], box['text'], ha='center', va='center',
                fontsize=11, bbox=bbox, transform=ax.transAxes)
    ax.set_title('PRISMA Flow Diagram', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'prisma_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Publication timeline
    years = analyzer.publication_years()
    if not years.empty:
        fig, ax = plt.subplots()
        ax.bar(years.index.astype(str), years.values, color='steelblue')
        ax.set_xlabel('Year')
        ax.set_ylabel('Number of Papers')
        ax.set_title('Publication Timeline')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'timeline.png', dpi=300)
        plt.close()

    # 3. Generative AI type distribution
    types = ['text', 'video', 'both', 'other']
    counts = [stats['text_only'], stats['video_only'], stats['both'], stats['other']]
    fig, ax = plt.subplots()
    ax.bar(types, counts, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax.set_xlabel('Generative AI Type')
    ax.set_ylabel('Number of Papers')
    ax.set_title('Distribution of Generative AI Types')
    for i, v in enumerate(counts):
        ax.text(i, v + 0.5, str(v), ha='center')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'ai_type_distribution.png', dpi=300)
    plt.close()

    # 4. Top primary models
    models = analyzer.model_usage().head(10)
    if not models.empty:
        fig, ax = plt.subplots()
        models.plot(kind='barh', ax=ax, color='coral')
        ax.set_xlabel('Number of Papers')
        ax.set_title('Top 10 Primary Models')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'top_models.png', dpi=300)
        plt.close()

    # 5. Research gaps
    gaps = analyzer.research_gaps()
    gap_names = [k.replace('_', ' ').title() for k in gaps.keys()]
    gap_percents = [v['percent'] for v in gaps.values()]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(gap_names, gap_percents, color='tomato')
    ax.set_xlabel('Percentage of Included Papers (%)')
    ax.set_title('Identified Research Gaps')
    for i, v in enumerate(gap_percents):
        ax.text(v + 1, i, f'{v:.1f}%', va='center')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'research_gaps.png', dpi=300)
    plt.close()

    print(f"✅ Visualisations saved to {FIGURES_DIR}")

# ----------------------------------------------------------------------
# 5. REPORT GENERATION
# ----------------------------------------------------------------------
def generate_text_report(analyzer: ReviewAnalyzer, stats: dict):
    report_path = RESULTS_DIR / 'systematic_review_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("SYSTEMATIC REVIEW: GENERATIVE AI IN AGRICULTURE\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")

        f.write("1. SUMMARY STATISTICS\n")
        f.write(f"   Total PDFs processed: {stats['total_papers']}\n")
        f.write(f"   Included studies: {stats['included']}\n")
        f.write(f"   Excluded: {stats['excluded']}\n")
        f.write(f"   Text‑only: {stats['text_only']}\n")
        f.write(f"   Video‑only: {stats['video_only']}\n")
        f.write(f"   Both text & video: {stats['both']}\n\n")

        f.write("2. TOP PRIMARY MODELS\n")
        models = analyzer.model_usage().head(10)
        for model, cnt in models.items():
            f.write(f"   {model}: {cnt}\n")

        f.write("\n3. MAIN AGRICULTURAL APPLICATIONS\n")
        apps = analyzer.application_freq().head(10)
        for app, cnt in apps.items():
            f.write(f"   {app}: {cnt}\n")

        f.write("\n4. RESEARCH GAPS\n")
        gaps = analyzer.research_gaps()
        for gap, data in gaps.items():
            f.write(f"   {gap.replace('_', ' ').title()}: {data['count']} papers ({data['percent']:.1f}%)\n")

        f.write("\n5. PUBLICATION YEARS\n")
        years = analyzer.publication_years()
        for yr, cnt in years.items():
            f.write(f"   {yr}: {cnt}\n")

    print(f"📄 Text report saved: {report_path}")

def save_results(analyzer: ReviewAnalyzer, stats: dict):
    # Save metadata CSV (already saved earlier)
    analyzer.df.to_csv(METADATA_CSV, index=False)
    # Save summary JSON
    summary = {
        'stats': stats,
        'top_models': analyzer.model_usage().head(10).to_dict(),
        'top_applications': analyzer.application_freq().head(10).to_dict(),
        'research_gaps': analyzer.research_gaps(),
        'years': analyzer.publication_years().to_dict(),
    }
    with open(RESULTS_DIR / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"💾 Results saved to {RESULTS_DIR}")

# ----------------------------------------------------------------------
# MAIN PIPELINE
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Systematic Review: Generative AI in Agriculture')
    parser.add_argument('--extract', action='store_true', help='Extract text from PDFs')
    parser.add_argument('--fill', action='store_true', help='Auto‑fill metadata CSV')
    parser.add_argument('--analyze', action='store_true', help='Run analysis and visualisations')
    parser.add_argument('--all', action='store_true', help='Run full pipeline')
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        print("\nExample usage:")
        print("  python run_review.py --all")
        return

    # Step 1: Extract
    if args.extract or args.all:
        papers, meta_dict = process_all_pdfs()
        # Save extracted metadata for later use
        with open(EXTRACTED_DIR / 'papers_metadata.json', 'w') as f:
            json.dump(meta_dict, f, indent=2)
        # Also save papers text as a single JSON (optional)
        # But we can keep them in individual .txt files already.
        print("✅ Extraction complete.")
    else:
        # Try to load previously extracted
        try:
            with open(EXTRACTED_DIR / 'papers_metadata.json', 'r') as f:
                meta_dict = json.load(f)
            papers = {}
            for pid in meta_dict.keys():
                txt_path = EXTRACTED_DIR / f"{pid}.txt"
                if txt_path.exists():
                    with open(txt_path, 'r', encoding='utf-8') as tf:
                        papers[pid] = tf.read()
            print(f"📖 Loaded {len(papers)} previously extracted papers.")
        except FileNotFoundError:
            print("❌ No extracted data found. Run with --extract first.")
            return

    # Step 2: Auto‑fill metadata
    if args.fill or args.all:
        df = auto_fill_metadata(papers, meta_dict)
        df.to_csv(METADATA_CSV, index=False)
        print(f"✅ Auto‑filled metadata saved to {METADATA_CSV}")
    else:
        if not METADATA_CSV.exists():
            print("❌ Metadata CSV not found. Run with --fill or --all first.")
            return
        df = pd.read_csv(METADATA_CSV)

    # Step 3: Analyze and visualise
    if args.analyze or args.all:
        analyzer = ReviewAnalyzer(df)
        stats = analyzer.summary_stats()
        create_visualisations(analyzer, stats)
        generate_text_report(analyzer, stats)
        save_results(analyzer, stats)
        print("\n🎉 Systematic review completed successfully!")

if __name__ == "__main__":
    main()
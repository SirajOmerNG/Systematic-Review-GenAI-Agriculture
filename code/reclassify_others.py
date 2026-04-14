# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 19:49:55 2026

@author: Superuser
"""

"""
Re‑classify papers labelled 'other' by scanning their full extracted text.
Run after the main pipeline (requires extracted_text folder and metadata CSV).
"""

import pandas as pd
import re
from pathlib import Path

# Paths
BASE = Path(r"C:/Users/Superuser/Desktop/Systematic Review")
EXTRACTED_DIR = BASE / "output" / "extracted_text"
METADATA_CSV = BASE / "output" / "results" / "metadata_filled.csv"
OUTPUT_CSV = BASE / "output" / "results" / "metadata_reclassified.csv"

# Enhanced keyword lists (more comprehensive)
TEXT_KEYWORDS = [
    'llm', 'language model', 'gpt', 'bert', 'transformer', 'text generation',
    'chatbot', 'nlp', 'question answering', 'rag', 'fine-tuned', 'prompt',
    'large language', 'generative text', 'natural language processing'
]

VIDEO_KEYWORDS = [
    'video generation', 'text-to-video', 'diffusion model', 'dall-e',
    'stable diffusion', 'midjourney', 'image generation', 'gan',
    'generative adversarial network', 'sora', 'video diffusion',
    'image-to-image', 'synthetic image', 'image synthesis', 'visual generation'
]

def classify_full_text(text: str) -> tuple:
    """Return (ai_type, evidence) based on full text."""
    text_lower = text.lower()
    has_text = any(kw in text_lower for kw in TEXT_KEYWORDS)
    has_video = any(kw in text_lower for kw in VIDEO_KEYWORDS)
    
    evidence = []
    if has_text:
        # find first matching keyword
        for kw in TEXT_KEYWORDS:
            if kw in text_lower:
                evidence.append(f"text:{kw}")
                break
    if has_video:
        for kw in VIDEO_KEYWORDS:
            if kw in text_lower:
                evidence.append(f"video:{kw}")
                break
    
    if has_text and has_video:
        return 'both', '; '.join(evidence)
    elif has_text:
        return 'text', evidence[0] if evidence else 'text keyword'
    elif has_video:
        return 'video', evidence[0] if evidence else 'video keyword'
    else:
        return 'other', 'no generative AI keywords'

def main():
    # Load metadata
    df = pd.read_csv(METADATA_CSV)
    print(f"Loaded {len(df)} papers. 'other' count: {(df['generative_ai_type'] == 'other').sum()}")
    
    # Filter only 'other' papers
    mask_other = df['generative_ai_type'] == 'other'
    other_ids = df.loc[mask_other, 'article_id'].tolist()
    
    print(f"\nRe‑classifying {len(other_ids)} 'other' papers using full text...")
    
    changes = []
    for paper_id in other_ids:
        txt_path = EXTRACTED_DIR / f"{paper_id}.txt"
        if not txt_path.exists():
            print(f"⚠️  Missing extracted text for {paper_id}")
            continue
        with open(txt_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
        
        new_type, evidence = classify_full_text(full_text)
        if new_type != 'other':
            changes.append((paper_id, new_type, evidence))
            # Update DataFrame
            df.loc[df['article_id'] == paper_id, 'generative_ai_type'] = new_type
    
    print(f"\n✅ Re‑classified {len(changes)} papers out of {len(other_ids)}:")
    for pid, typ, ev in changes[:20]:  # show first 20
        print(f"  {pid}: {typ}  ({ev})")
    if len(changes) > 20:
        print(f"  ... and {len(changes)-20} more.")
    
    # Save updated CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n💾 Updated metadata saved to: {OUTPUT_CSV}")
    
    # New distribution
    new_counts = df['generative_ai_type'].value_counts()
    print("\n📊 New distribution after re‑classification:")
    for typ, cnt in new_counts.items():
        print(f"  {typ}: {cnt} ({cnt/len(df)*100:.1f}%)")

if __name__ == "__main__":
    main()
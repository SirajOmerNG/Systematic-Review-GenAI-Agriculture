Systematic Review: Generative AI in Agriculture (2020–2026)
https://img.shields.io/badge/License-MIT-yellow.svg
https://img.shields.io/badge/python-3.11+-blue.svg
https://img.shields.io/badge/PRISMA-2020-brightgreen

This repository contains the complete code, metadata, figures, and reports for a systematic literature review on the use of Generative Artificial Intelligence (GenAI) in agriculture. The review follows the PRISMA 2020 guidelines and analyses 81 papers published between 2020 and April 2026.

# 1: Key Findings (Executive Summary)
Exponential growth: 35 papers in 2025, 18 already in the first four months of 2026.

Dominant models: GANs (7 papers), diffusion models (4), CNNs (4).

Generative AI types: Text‑only (20 papers), video‑only (17), both (4), other (40).

Applications: 65% of papers only report a “general agricultural application” – specificity is lacking.

Critical research gaps (based on 81 included papers):

100% lack field validation (no real‑world trials).

100% do not integrate with process‑based crop models (e.g., DSSAT, APSIM).

96.3% ignore biological or physical constraints.

95.1% lack human‑centred evaluation (farmers, agronomists).

All visualisations and the annotated metadata file are included. The full manuscript will be added later.

# 2: Repository Structure
text
Generative-AI-Agriculture-Systematic-Review/
│
├── code/                         # All Python scripts
│   ├── run_review.py             # Main pipeline: extraction, auto‑fill, analysis
│   └── reclassify_others.py      # Re‑classifies 'other' papers using full text
│
├── data/                         # Metadata and extracted text (if not too large)
│   ├── metadata_filled.csv       # Final annotated metadata (81 papers)
│   └── extracted_text/           # (optional) Full text per paper – not tracked if large
│
├── figures/                      # All generated visualisations (PNG)
│   ├── ai_type_distribution.png
│   ├── prisma_diagram.png
│   ├── research_gaps.png
│   ├── timeline.png
│   ├── top_models.png
│   └── (any other figures)
│
├── output/                       # Generated reports (regenerable)
│   ├── results/
│   │   ├── systematic_review_report.txt
│   │   └── analysis_summary.json
│   └── (extracted_text/ can be regenerated)
│
├── paper/                        # (to be added) Full manuscript
│   └── README.md                 # Placeholder
│
├── .gitignore
├── LICENSE                       # MIT license
├── README.md                     # This file
└── requirements.txt              # Python dependencies

# 3: How to Reproduce the Analysis
1. Clone the repository
bash
git clone https://github.com/yourusername/Generative-AI-Agriculture-Systematic-Review.git
cd Generative-AI-Agriculture-Systematic-Review
2. Set up a Python environment (recommended)
bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
3. Install dependencies
bash
pip install -r requirements.txt
4. Run the full pipeline
Note: The original PDFs are not included due to copyright. To reproduce the extraction, place your own PDF collection in a folder named pdfs/ (ignored by git). Alternatively, you can directly use the provided data/metadata_filled.csv and skip extraction.

Option A – Full extraction + analysis (requires PDFs)
bash
python code/run_review.py --all
This will:

Extract text from all PDFs in pdfs/

Auto‑fill metadata

Generate all figures and reports in output/

Option B – Analyse only (using existing metadata)
bash
python code/run_review.py --analyze
This will read data/metadata_filled.csv and produce all figures and the text report.

5. Re‑classify “other” papers (optional)
If you have the full extracted text (from step 4), you can re‑scan papers that were initially labelled other to catch missed generative AI keywords:

bash
python code/reclassify_others.py
This updates the metadata and saves a new CSV as metadata_reclassified.csv.

# 4: Results Summary
Metric	Value
Total papers analysed	81
Text‑only GenAI	20
Video‑only GenAI	17
Both	4
Top primary model	GAN (7 papers)
Most common application	“General agricultural” (65%)
Papers with field validation	0
Papers integrating crop models	0
Figures (preview)
Figure	Description
prisma_diagram.png	PRISMA flow diagram (81 included, 0 excluded)
timeline.png	Publication years (2018–2026)
ai_type_distribution.png	Text vs video vs both vs other
top_models.png	Frequency of primary models (GAN, diffusion, CNN, …)
research_gaps.png	Four major gaps (100% lack field validation, etc.)
All figures are in the figures/ folder.

📝 Citation
If you use this repository or its data, please cite:

Siraj O O et al. (2026). Systematic review of generative AI in agriculture: trends, models, and research gaps. Journal, vol(issue), pages. DOI (to be added).

BibTeX entry (will be updated with final paper details):

bibtex
@article{siraj2026systematic,
  author       = {Siraj O O and others},
  title        = {Systematic review of generative {AI} in agriculture: trends, models, and research gaps},
  journal      = {Journal},
  year         = {2026},
  volume       = {to be determined},
  number       = {to be determined},
  pages        = {to be determined},
  doi          = {to be added},
  note         = {Full paper forthcoming}
}

# * Contributing *
Issues, suggestions, and pull requests are welcome. For major changes, please open an issue first to discuss.

# License
This project is licensed under the MIT License – see the LICENSE file for details.

#🙏 Acknowledgements
Software: PyMuPDF (fitz), pandas, numpy, scikit‑learn, matplotlib, seaborn, tqdm.

Guidelines: PRISMA 2020 statement.

Community: All researchers who published the reviewed papers and made their work openly accessible.

# Contact
For questions about the code or the review, please open an issue on GitHub or contact the corresponding author (email to be added).

Last updated: April 2026
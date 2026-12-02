# XAI2026 group project, dataset 6: sentiment of movie-review sentences

Group 20: Galal Abouelella, Casper Audenaert, Raha Ghazi, Piero Patricio Parodi Contreras

We explain the pretrained `distilbert-base-uncased-finetuned-sst-2-english` on the 872 SST-2
validation sentences and answer the three mandatory questions plus one extra of type B (negation).

## Files

| Path | What it is |
|---|---|
| `XAI2026_D6_sentiment.ipynb` | The code. Runs top to bottom and makes every figure, table and number. |
| `figures/` | Fig. 1 to 5 and the supporting Fig. S1 and S2, written by the notebook. |
| `results.json` | Every number quoted on the poster and in the report, written by the notebook. |
| `poster/poster.html`, `poster/poster.pdf` | A3 portrait poster (the size the course prints). Edit the HTML, then print it to PDF (command below). |
| `report/XAI2026_D6_report.docx`, `.pdf` | Report: 3 pages plus the 4th page. |
| `poster/session_prep.md` | Pitch outline and answers to the questions the teachers are likely to ask. |
| `dev/` | Build scripts: `nb_src.py` is the notebook source, `build.py` turns it into the notebook, `build_report.py` writes the report from `results.json`. |

## How to run

Open the notebook in Colab, choose *Runtime > Change runtime type > T4 GPU* and *Run all*. It installs
`lime==0.2.0.1` and `shap==0.49.1`, downloads the data and the model, and prints all package versions.
On an 8-core laptop CPU without a GPU the full run took 36 and 42 minutes in two runs, most of it SHAP on all 872 sentences;
the GPU is there to bring it under the 15-minute target. `FAST = True` in the second code cell gives a
7-minute smoke test on 120 sentences.

Rebuild the report after a rerun: `cd dev && python build_report.py` (needs Microsoft Word for the PDF).
Print the poster: `chrome --headless=new --no-pdf-header-footer --print-to-pdf=poster/poster.pdf poster/poster.html`.

## Still to do by the group

- Contribution statement and AI-use statement: notebook cell 1 and report page 4. The course requires the
  AI-use statement to say which tools were used, for what and for which parts.
- Repository link on report page 4 (the poster QR code points to github.com/Casper-Audenaert/XAI).
- Run the notebook once on Colab GPU and note the run time in cell 1.
- After 4 December: the feedback and what changed, on report page 4.

## Pass checklist

| # | Item | Where |
|---|---|---|
| P1 | Poster PDF with the content of section 6.1 | `poster/poster.pdf` (upload by Wed 2 Dec, 23:59) |
| P2 | Task, model, test performance vs a simple baseline, right split | Poster strip under the title; report §1; notebook Table 1. The model is pretrained, so all 872 sentences are the test set and nothing is tuned on them. |
| P3 | Explicit 1 to 3 sentence answer per question | Poster, blue box in each panel; report §2 to §4, "Answer" |
| P4 | Figure or table from a course method, with settings | Q1: Fig. 1, 2 (SHAP, LIME); Q2: Fig. 3 (deletion test); Q3: Fig. 4 (controlled pairs, SHAP). Settings in each "Evidence" paragraph. |
| P5 | At least one answer checked with a second method or sensitivity test | Q1: LIME seeds and exact Shapley (Fig. S1); Q2: [MASK] instead of deletion; Q3: SHAP vs pairs (Fig. S2) |
| P6 | No causal claims; at least one limitation | Poster "What we cannot claim"; report §6 and every "Caveat" |
| P7 | Extra labelled and with a result | Extra B, negation: poster panel, report §5, Fig. 5 |
| R1 | At most 3 pages plus a 4th page | `report/XAI2026_D6_report.pdf` |
| R2 | Answer, Evidence, Check, Caveat per question; extra and limitations | Report §2 to §6 |
| R3 | Poster feedback addressed | Report page 4 (after 4 Dec) |
| C1 | Runs top to bottom, loads data by code, about 15 min | Notebook, first cell explains the hardware choice |
| C2 | All numbers from code, seeds fixed, versions printed | `results.json`, notebook cell 2 |
| C3 | Frozen copy uploaded | Zip this folder |

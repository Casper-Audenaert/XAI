# Dataset 6: what does a sentiment model listen to?
**Explainable AI (ML755N), HT2026, group project.** Group 20: Galal Abouelella, Casper Audenaert, Raha Ghazi, Piero Patricio Parodi Contreras

**Data and model.** SST-2 validation sentences (872, labels known) and the pretrained
`distilbert-base-uncased-finetuned-sst-2-english`, used as a black box. We train nothing.

**How to run.** Open in Colab, choose *Runtime > Change runtime type > T4 GPU*, then *Run all*.
The notebook installs two packages, downloads the data and the model (268 MB), and writes every
figure to `figures/` and every number we quote to `results.json`. Seeds are fixed and package
versions are printed in the second code cell.

**Run time and hardware.** SHAP on all 872 sentences needs about 200,000 model calls and dominates
the run time. On our 8-core laptop CPU, without a GPU, the whole notebook took 36 and 42 minutes in two runs
(SHAP about 21 min, LIME 7 min, the LIME seed check 4 min, the rest a few minutes). The free Colab CPU has 2 cores and would be
slower than that, so we run it on the free Colab GPU, where the model calls are much faster.
For a quick test on CPU, set `FAST = True` in the second code cell: it explains 120 sentences
instead of 872 and takes about 7 minutes (its numbers differ from the report).

**Figure numbers** match the poster and the report: Fig. 1 to Fig. 5 and Tables 1 to 4.
Fig. S1 and S2 are supporting figures that stay in this notebook.

**Contribution statement.** Galal Abouelella: Q1 (SHAP, LIME and leave-one-out, Fig. 1, 2 and S1, Table 2). Casper Audenaert: data, model and baseline (Table 1), Q2 deletion test (Fig. 3, Table 3), the repository. Raha Ghazi: Q3 names and countries (Fig. 4, S2, Table 4). Piero Patricio Parodi Contreras: extra B on negation (Fig. 5) and the limitations. All four: the poster, the report and reviewing all code and text. Agreed by all four members.

**AI-use statement.** We used Claude Code (Anthropic, Claude Opus 5.5) as an AI assistant for two things: to help write the Python code in the notebook, and to draft and polish the text of the poster and the report. All numbers, figures and tables come from running the notebook, not from the assistant. We have reviewed the code and the text and can explain every part of it.

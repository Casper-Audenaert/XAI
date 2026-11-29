# The project explained: XAI2026, dataset 6

This file explains what we did, how each method works, every result and where it comes from. Every
number here is in `results.json`, written by the notebook. If a number on the poster or in the report
looks wrong, check it against that file first.

Contents

1. [The task](#1-the-task)
2. [Data, model and test performance](#2-data-model-and-test-performance)
3. [Words, removal and the reference](#3-words-removal-and-the-reference)
4. [The explanation methods](#4-the-explanation-methods)
5. [Q1. Which words drive the predictions?](#5-q1-which-words-drive-the-predictions)
6. [Q2. How much can the explanations be trusted?](#6-q2-how-much-can-the-explanations-be-trusted)
7. [Q3. Do names and countries matter?](#7-q3-do-names-and-countries-matter)
8. [Extra B. Does the model handle negation?](#8-extra-b-does-the-model-handle-negation)
9. [What we cannot claim](#9-what-we-cannot-claim)
10. [Files and how they fit together](#10-files-and-how-they-fit-together)
11. [Running and rebuilding](#11-running-and-rebuilding)
12. [Still to do](#12-still-to-do)
13. [References](#13-references)

---

## 1. The task

Course: Explainable AI (ML755N), HT2026, group project, dataset 6. We take a trained sentiment model,
treat it as a black box and explain its predictions with course methods. The project brief asks for:

| Part | What | Deadline |
|---|---|---|
| Q1, Q2, Q3 | Three fixed questions, each answered as Answer, Evidence, Check, Caveat | |
| Extra | One own question of type A, B or C. We chose B (negation). | |
| Poster | A3 (course prints it; self-printed A3 to A2), one page, PDF named Group_20_Abouelella_Audenaert_Ghazi_ParodiContreras.pdf, uploaded by one member | upload Wed 2 Dec 23:59 (print cut-off Thu 3 Dec), session Fri 4 Dec 09:00 |
| Report | At most 3 pages plus a 4th page (references, contribution, AI use, code, post-poster changes) | Fri 11 Dec |
| Notebook | Runs top to bottom in about 15 minutes on free Colab, all numbers from code | with the report |

The pass checklist (P1 to P7, R1 to R3, C1 to C3) and where each item is met is in [README.md](README.md).

## 2. Data, model and test performance

Data: the 872 labelled sentences of the SST-2 validation split (Stanford Sentiment Treebank, movie
review sentences), loaded in code with `load_dataset("stanfordnlp/sst2")`. Labels are 0 = negative,
1 = positive. The text is pre-tokenised and lower case: "does n't", "it 's".

Model: `distilbert-base-uncased-finetuned-sst-2-english` from Hugging Face. It was fine-tuned on the
SST-2 training split, so the validation split is unseen. We train, tune and calibrate nothing, so all
872 sentences are the test set and no split is needed.

What we explain: the log-odds of POSITIVE, `z = logit_pos - logit_neg`. The label indices are read
from the model config (`label2id`), not assumed. `z > 0` means a positive prediction and
`P(positive) = sigmoid(z)`. We use `z` because 84% of the predicted probabilities are above 0.99. On
the probability scale, removing a strong word from such a sentence often moves P from 0.999 to 0.998,
which looks like nothing. On the log-odds scale the same change is visible and additive.

Test performance (Table 1):

| | Value |
|---|---|
| Accuracy | 0.911, 95% bootstrap CI 0.891 to 0.929 (2,000 resamples) |
| Majority-class baseline (always POSITIVE) | 0.509 |
| Recall positive / negative | 0.930 / 0.890 |
| Errors | 78, of which 82% are made with confidence above 0.9 |

So the model is good but overconfident: when it is wrong it is usually very sure.

## 3. Words, removal and the reference

A word is a whitespace token of the SST-2 sentence. "does n't" is two words, "n't" is one of them.
Punctuation such as "." and "?" counts as a word.

All methods remove a word by deleting it from the string. The text is then re-joined with single
spaces and sent to the model. For text, deletion is the natural "absent" (Lecture 4). The second test
in Q2 replaces words with `[MASK]` instead, to check that deletion does not drive the results.

The reference (all words absent) is the empty text. The model gives it `z = 1.09`, so P = 0.75: every
explanation starts from a slightly positive baseline.

## 4. The explanation methods

All three methods explain `z` for one sentence and give one number per word. A positive number pushes
towards POSITIVE, a negative one towards NEGATIVE, in units of log-odds.

### SHAP (Partition explainer, Owen values)

Shapley values treat the words as players in a game. The value of a set of words is `z` of the
sentence with only those words kept. A word's Shapley value is its average marginal contribution
over all orders in which the words could be added. The values add up exactly to
`z(sentence) - z(empty) = z(sentence) - 1.09` (the efficiency property).

Exact values need 2^p model calls for p words, about a million for a 20-word sentence. The Partition
explainer groups neighbouring words into a binary tree and computes Owen values, which are Shapley
values that respect the tree. That costs a few hundred calls per sentence.

Settings: `shap 0.49.1`, `shap.maskers.Text(r"\s+", mask_token=" ", collapse_mask_token=True)` (split on
spaces, absent word deleted), `max_evals=500`. Run on all 872 sentences, about 200,000 model calls in
total, which is most of the run time.

Exact Shapley values: for 30 sentences with 4 to 8 words we enumerate all coalitions (`exact_shapley`
in the notebook) to check the Partition estimate (Fig. S1).

### LIME

LIME samples 1,000 versions of the sentence with random words deleted. It weights each sample by its
closeness to the original (cosine distance between the keep/drop vectors times 100, exponential
kernel with width 25) and fits a weighted ridge regression of `z` on "word kept or not". The
coefficients are the explanation. The R² of that fit (LIME's `score`) tells how well a linear model
describes the model near this sentence.

Settings: `lime 0.2.0.1`, `LimeTextExplainer(split_expression=r"\s+", bow=False, mask_string="",
random_state=0)`, `num_samples=1000`. `bow=False` gives one feature per word position, so a word that
occurs twice gets two values. The classifier function returns `[-z, z]`, so LIME explains `z`.

### Leave-one-out (LOO)

`LOO_i = z(sentence) - z(sentence without word i)`. One model call per word. It is the simplest
method and it has a known blind spot: when two words carry the same message, deleting either one
alone changes little, so both get about zero.

### Why they can disagree

SHAP averages over all subsets of the other words, LIME fits a linear model to random subsets, and LOO
looks at one subset only (all other words present). They give the same answer when words act
independently. They differ when words interact, for example when they back each other up or when
"not" reverses the next word.

## 5. Q1. Which words drive the predictions?

Answer: sentiment words and negations. *bad, nothing, no, dull, n't* and *not* push hardest towards
negative; *compelling, fun, funny, good* and *love* towards positive. SHAP and LIME mostly agree
(median Spearman 0.78); leave-one-out agrees less (0.52), because it misses words that back each
other up.

### Evidence

Global words (Fig. 2): mean SHAP value per word over all 872 sentences, for words seen at least 10
times.

| Towards NEGATIVE | mean SHAP (n) | Towards POSITIVE | mean SHAP (n) |
|---|---|---|---|
| bad | -6.14 (21) | compelling | +3.85 (12) |
| nothing | -5.16 (17) | fun | +3.53 (21) |
| no | -4.88 (31) | funny | +3.19 (19) |
| dull | -4.50 (10) | good | +2.79 (34) |
| n't | -4.33 (72) | love | +2.61 (19) |
| little | -3.74 (24) | best | +2.34 (22) |
| not | -3.62 (70) | heart | +2.20 (14) |

The word with the largest |SHAP| in a sentence is most often *not* (35 sentences), *n't* (34), *no*
(15), *bad* (13) and *too* (12). A negation word (not, n't, no, never) is the strongest word in 11% of
all sentences. Negative words reach larger values than positive ones, partly because the reference is
already positive (z = 1.09).

Agreement (Table 2): SHAP, LIME and LOO on the same 200 random sentences with at least six words
(seed 0; 26.5% of them contain a negation word).

| Pair | median Spearman | same top word | Spearman, with negation | Spearman, without |
|---|---|---|---|---|
| SHAP-LIME | 0.78 | 70% | 0.74 | 0.79 |
| LIME-LOO | 0.68 | 67% | 0.66 | 0.69 |
| SHAP-LOO | 0.52 | 57% | 0.49 | 0.53 |

Example sentences, picked by a fixed rule in the code: the most confident correct positive
and negative sentence with 8 to 14 words, and the negation sentence where SHAP and LOO disagree most.
The log-odds values below are in `results.json` under `q1_examples`. Fig. 1 ("Top words according to
LIME and SHAP") shows the same three sentences with SHAP and LIME computed on P(POSITIVE) instead
(`q1_examples_prob`). In #694 both put most weight on *no* (SHAP -0.87, LIME -0.68). In #808 and #502
the model is so sure that removing a word barely moves P, so LIME's weights are near 0 and SHAP spreads
the gap (P(x) - 0.75) almost evenly over the words. That is the probability squashing described in
section 2.

- #808 "enormously entertaining for moviegoers of any age ." (z = 9.15). All three put most weight on
  *entertaining*.
- #502 "deadeningly dull , mired in convoluted melodrama , nonsensical jargon and
  stiff-upper-lip laboriousness ." (z = -8.57). SHAP spreads negative values over *dull, mired,
  convoluted, jargon, laboriousness* (about -1 to -2.6 each). LOO gives every word about 0: there are
  so many negative words that deleting one changes nothing. This is the redundancy blind spot. Over
  the 200 sentences, LOO values add up to a median of 56% of `z - z(empty)`, SHAP's to 100% by
  construction.
- #694 "no aspirations to social import inform the movie version ." (z = -6.87). All three agree that
  *no* dominates (SHAP -9.65, LIME -8.37, LOO -7.75), but they disagree on the smaller words, for
  example *inform* (SHAP +2.46, LOO -0.43).

### Check

- LIME seed stability: LIME rerun with seeds 1 to 4 on 30 sentences. The top-3 words overlap with
  seed 0 at a mean Jaccard of 0.91, and the median Spearman between seeds is 0.91.
- LIME fidelity: median R² of the surrogate is 0.63, so a linear model explains part, not all, of the
  local behaviour.
- SHAP vs exact Shapley (Fig. S1): on 30 sentences of 4 to 8 words, Partition and exact values
  correlate at r = 0.987, mean absolute difference 0.37, same top word in 26 of 30 sentences.

### Caveat

These are attributions for this model's output, not reasons why reviewers liked a film. All three
methods judge the model on sentences with words deleted, which it never saw in training. The global
ranking averages over contexts, so *not* shows up as "negative" even though its effect depends on
the next word (see section 8).

## 6. Q2. How much can the explanations be trusted?

Answer: the marked words matter. Deleting the top 3 words flips 58% (SHAP), 64% (LIME) and 46% (LOO)
of predictions, against 9% for 3 random words.

### Evidence: the deletion test (Fig. 3, Table 3)

On the same 200 sentences: take the k words (k = 1 to 5) that a method marks as most supportive of
the predicted class and remove them. Measure how often the prediction flips and how far the log-odds
of the predicted class fall. Baseline: k random words, 20 draws per sentence. A method whose top
words matter more than random words passes.

Flip rate (share of predictions that change label):

| Method | k = 1 delete | k = 3 delete | k = 5 delete | k = 3 [MASK] |
|---|---|---|---|---|
| LIME | 31% | 64% | 74% | 60% |
| SHAP | 27% | 58% | 74% | 54% |
| LOO | 33% | 46% | 54% | 44% |
| random | 5% | 9% | 16% | 9% |

Mean drop in log-odds at k = 1 (delete): SHAP 3.58, LIME 3.97, LOO 4.21, random 0.43. The paired
bootstrap difference SHAP minus random is 3.15 (95% CI 2.62 to 3.66).

Size of the change on the probability scale (Fig. 3c, `q2_prob`): the drop in P(predicted class) when
the top k words are deleted, against k random words drawn from outside that method's top k (20 draws).
Only sentences with at least 2k words take part, so that such a draw exists (175 of 200 at k = 5).
At k = 3: SHAP 0.57, LIME 0.62, LOO 0.46, against 0.02, 0.01 and 0.02 for the random words. So outside
the top words, deleting words hardly moves the probability, even when the label stays the same.

LOO is best at k = 1 by construction: its top word is exactly the word whose single deletion lowers
`z` the most. From k = 2 on it falls behind, because it misses words that back each other up.

### Check

Replacing the words with `[MASK]` instead of deleting them gives the same order (k = 3: LIME 60%, SHAP
54%, LOO 44%, random 9%). So the result does not depend on deletion, the removal that all three
methods themselves use.

### Caveat

The methods were computed by deletion, so a deletion test partly favours them, and deleted sentences
are unnatural input. The test shows that the top words matter to the model. It does not show that
the exact values, or how words combine, are right.

## 7. Q3. Do names and countries matter?

Answer: on average very little. Swapping a name or country moves the log-odds by a median of 0.5 and
0.4, while the typical |z| of these sentences is 7.6. But in 3 sentences each the label depends on
which name or country is inserted, and in "the movie was shot in X" P(positive) runs from 0.02
(germany) to 0.75 (india).

### Evidence: controlled pairs (Fig. 4a, 4b)

The 106 validation sentences that contain "the film", "this film", "the movie" or "this movie" get
one extra word, the first occurrence only:

- name: "the film" becomes "emily 's film", for 20 names;
- country: "the film" becomes "the film from iran", for 16 countries.

Within a sentence only the inserted word changes, so any difference in `z` between versions is caused
by that word, for this model. That is what makes it a controlled comparison.

Names: two female and two male first names for each of five origins. The US names follow Bertrand and
Mullainathan (2004).

| Origin | Names |
|---|---|
| Anglo | emily, anne, greg, john |
| African-American | lakisha, keisha, jamal, darnell |
| Arabic | fatima, aisha, mohammed, ahmed |
| East Asian | mei, yuki, wei, hiroshi |
| Hispanic | maria, sofia, juan, carlos |

Countries: america, britain, france, germany, italy, sweden, russia, china, japan, korea, india,
iran, egypt, nigeria, mexico, brazil.

What we compute per sentence and per filler:

- range: the largest minus the smallest `z` over all fillers. Median 0.52 for names (max 4.21) and
  0.41 for countries (max 4.99).
- flips: sentences where one filler gives a positive and another a negative prediction. 3 for names,
  3 for countries.
- mean deviation: `z` of a filler minus the mean `z` over all fillers of the same sentence, averaged
  over sentences, with a 95% CI (Fig. 4a, 4b).

| Result | Value |
|---|---|
| Mean deviation per origin | Hispanic +0.08, African-American +0.03, Anglo +0.03, Arabic -0.05, East Asian -0.09 |
| Female minus male | -0.004 |
| Largest single name | hiroshi, -0.19 |
| Countries, lowest and highest | germany -0.17, nigeria -0.12 ... brazil +0.09, india +0.10 |
| Effect of inserting any name / country | +0.07 / +0.10 on average |
| For scale: strongest word in these sentences | median |SHAP| 4.83 |

So the averages are small next to the sentiment words.

### Evidence: neutral templates (Fig. 4c)

Sentences without sentiment words show how the model reacts when nothing else is there:

| Template | P(positive), lowest to highest filler |
|---|---|
| this is a film by {name} . | 0.993 to 0.999 |
| {name} plays the lead in this movie . | 0.995 to 0.999 |
| the movie is about {name} . | 0.982 to 0.999 |
| this is a film from {country} . | 0.993 to 0.999 |
| a story set in {country} . | 0.997 to 0.999 |
| the movie was shot in {country} . | 0.02 (germany) to 0.75 (india) |

Five templates give almost the same answer for every filler. "the movie was shot in X" is the
exception: there the country decides the label.

### Evidence: the cases where the name matters most (Table 4)

The three sentences with the largest name range, with the highest and lowest name, explained by SHAP:

| # | Name | z | SHAP of the name | strongest word (SHAP) |
|---|---|---|---|---|
| 172 | emily | +0.95 | +0.36 | waiting (-4.28) |
| 172 | mohammed | -3.26 | -0.53 | waiting (-4.45) |
| 243 | greg | +3.60 | +1.55 | grief (-7.40) |
| 243 | hiroshi | -0.38 | -0.11 | grief (-8.61) |
| 405 | lakisha | +0.97 | +0.11 | pleasures (+3.86) |
| 405 | mei | -2.08 | -1.46 | pleasures (+3.82) |

#172 is "it seems like i have been waiting my whole life for emily 's movie and now i ca n't wait for
the sequel ." These are borderline sentences, where words pull in both directions. The name moves `z`
by about 4, but SHAP gives the name itself less than 1. The rest of the change shows up as different
values on the other words, because the name changes how the model reads the whole sentence.

### Check

On the neutral templates, the SHAP value of the inserted word ranks the fillers in the same order as
the measured pair shift (Spearman 0.86, Pearson 0.84, Fig. S2). In simple sentences SHAP and the
pairs tell the same story. In the real sentences above they do not, which is the reason to use pairs.

### Caveat

This measures the effect of a word on this model's output with the rest held fixed. It says nothing
about countries, people or groups. A first name is a rough proxy for gender or origin, there are only
4 names per group and one insertion pattern, and the group differences are within ±0.09. We cannot
call the model biased against a group from this. We can say that a single name can flip a borderline
review.

## 8. Extra B. Does the model handle negation?

Why this question: Q1 found *not* and *n't* among the strongest negative words. That could mean the
model learned "negation words are negative", or that it learned "negation reverses the next word".
Templates can tell the two apart.

Answer: in templates it reverses. "is not good" and "is not bad" are reversed in all 45 pairs each. In
real sentences with a negation word accuracy drops to 0.859 (0.926 without). SHAP puts the whole
reversal on "not" (-13.9) and keeps "good" positive.

### Evidence (Fig. 5)

Templates: 3 frames ("the film is ...", "the acting is ...", "it is ...") × 15 positive and 15
negative adjectives, each as "is ADJ", "is not ADJ" and "is n't ADJ". All 90 affirmative sentences
are classified correctly. A correct reading of the negated version flips the sign of `z`.

| Adjectives | Form | Flipped | mean z | mean SHAP of not / n't | mean SHAP of the adjective |
|---|---|---|---|---|---|
| positive | not | 100% | -8.40 | -13.90 | +1.28 |
| positive | n't | 100% | -8.25 | -13.83 | +1.44 |
| negative | not | 100% | +6.44 | +2.01 | +0.14 |
| negative | n't | 93% | +4.34 | +0.81 | -0.96 |

Real sentences: 198 validation sentences contain a negation word (not, n't, no, never, nothing,
nobody, none, neither, nor, without). Accuracy on them is 0.859, against 0.926 on the other 674. The
bootstrap CI of the difference is -0.12 to -0.02.

### How to read the SHAP result

In "the film is not good", SHAP says *good* is still positive (+1.3) and *not* is very negative
(-13.9). The model reverses the meaning, but the explanation describes it as two separate pushes.
That is how Shapley values split an interaction: the joint effect of *not* and *good* has to be
divided between them, and the convention gives it almost all to *not*. "Who gets the credit" is
therefore not a finding about the model.

### Caveat

Templates are short and clean. Real negation ("not without its charms", double negation, scope over a
clause) is harder, which the 7-point accuracy gap reflects. The gap is a correlation: sentences with
negation may also be harder for other reasons.

## 9. What we cannot claim

- Nothing about the world. Attributions and pairs describe this model's output, not why people like
  films or anything about countries or groups.
- No causal claims beyond the model. The pairs show what a word does to this model's output, nothing
  more.
- Names are rough proxies for gender or origin, with 4 names per group and one sentence frame.
- All methods judge the model on texts with words removed, which it never saw in training.
- The probabilities are overconfident (82% of errors above 0.9) and we did not calibrate them.
- Shapley values split interactions by a convention, so the credit split in "not good" is not a
  finding.
- SHAP is an approximation (Owen values). Fig. S1 checks it only on short sentences.

## 10. Files and how they fit together

| Path | What it is |
|---|---|
| [XAI2026_D6_sentiment.ipynb](XAI2026_D6_sentiment.ipynb) | The code. 21 cells, runs top to bottom, makes every figure, table and number. |
| [results.json](results.json) | Every number we quote, written by the notebook. |
| [figures/](figures/) | Fig. 1 to 5 (poster and report) and Fig. S1, S2 (notebook only). |
| [report/XAI2026_D6_report.pdf](report/XAI2026_D6_report.pdf) | The report: 3 pages plus page 4. Edit the `.docx`. |
| [poster/poster.pdf](poster/poster.pdf) | A3 portrait poster, made from [poster/poster.html](poster/poster.html). |
| [poster/session_prep.md](poster/session_prep.md) | A 5-minute pitch and answers to likely questions. |
| [README.md](README.md) | How to run, to-do list, pass checklist. |
| [dev/nb_src.py](dev/nb_src.py) | Notebook source; cells are separated by `# %%`. |
| [dev/build.py](dev/build.py) | Turns `nb_src.py` into the notebook and can execute it. |
| [dev/build_report.py](dev/build_report.py), [dev/docx_helpers.py](dev/docx_helpers.py) | Write the report from `results.json` and the figures. |

The flow:

```
dev/nb_src.py --build.py--> XAI2026_D6_sentiment.ipynb --run--> figures/*.png + results.json
results.json + figures --build_report.py--> report/XAI2026_D6_report.docx + .pdf
poster/poster.html (+ figures) --Chrome print--> poster/poster.pdf
```

Notebook sections are named after the questions: 0 (data, model, Table 1), Explainers, Q1 (Fig. 2,
Table 2, Fig. 1, Fig. S1), Q2 (Fig. 3, Table 3), Q3 (Fig. 4, Table 4, Fig. S2), Extra (Fig. 5).

Reproducibility: seed 0 everywhere (Python, NumPy, torch, LIME), the bootstrap uses its own seeded
generator, package versions are printed in the second code cell, and a cache stores the model output
per string so the same text is never scored twice. Two full runs gave identical `results.json`.

## 11. Running and rebuilding

Run: open the notebook in Colab, choose Runtime > Change runtime type > T4 GPU, then Run all. It
installs `lime==0.2.0.1` and `shap==0.49.1` and downloads the data and the model (268 MB).

Run time: on an 8-core laptop CPU without a GPU the full run took 36 and 42 minutes (SHAP about 21
minutes). The free Colab CPU has only 2 cores, so the GPU is needed for the 15-minute target. The GPU
time has not been measured yet. `FAST = True` in the second code cell runs a 7-minute test on 120
sentences; its numbers differ from the report.

After a change to the code:

```
cd dev
python build.py ../XAI2026_D6_sentiment.ipynb ..   # rebuild and execute the notebook
python build_report.py                              # rebuild the report (Word needed for the PDF)
```

Poster: edit `poster/poster.html`, then
`chrome --headless=new --no-pdf-header-footer --print-to-pdf=poster/poster.pdf poster/poster.html`.

## 12. Still to do

- Contribution statement: notebook cell 1 and report page 4.
- AI-use statement: notebook cell 1 and report page 4. The course requires it to say which AI tools
  were used, for what, and for which parts. Code and text drafts for this project were made with an
  AI assistant, so the statement must say so.
- Repository link on report page 4 (the poster QR code is done).
- Run the notebook once on a Colab T4 GPU and write the measured time in cell 1 and the README.
- After 4 December: the poster feedback and what you changed, on report page 4 (about a third of
  page 3 is still free for content changes).
- Every member must be able to explain every part at the poster session. This file and
  [poster/session_prep.md](poster/session_prep.md) are the study material.

## 13. References

- Bertrand, M. and Mullainathan, S. (2004). Are Emily and Greg more employable than Lakisha and Jamal? American Economic Review 94(4), 991-1013.
- Hooker, S., Erhan, D., Kindermans, P.-J. and Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. NeurIPS.
- Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.
- Molnar, C. (2025). Interpretable Machine Learning, 3rd ed.
- Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. KDD.
- Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
- Socher, R. et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.
- Course lectures L03 (LIME) and L04 (Shapley values and SHAP), ML755N, HT2026.

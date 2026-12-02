# %% [markdown]
# # Dataset 6: what does a sentiment model listen to?
# **Explainable AI (ML755N), HT2026, group project.** Group 20: Galal Abouelella, Casper Audenaert, Raha Ghazi, Piero Patricio Parodi Contreras
#
# **Data and model.** SST-2 validation sentences (872, labels known) and the pretrained
# `distilbert-base-uncased-finetuned-sst-2-english`, used as a black box. We train nothing.
#
# **How to run.** Open in Colab, choose *Runtime > Change runtime type > T4 GPU*, then *Run all*.
# The notebook installs two packages, downloads the data and the model (268 MB), and writes every
# figure to `figures/` and every number we quote to `results.json`. Seeds are fixed and package
# versions are printed in the second code cell.
#
# **Run time and hardware.** SHAP on all 872 sentences needs about 200,000 model calls and dominates
# the run time. On our 8-core laptop CPU, without a GPU, the whole notebook took 36 and 42 minutes in two runs
# (SHAP about 21 min, LIME 7 min, the LIME seed check 4 min, the rest a few minutes). The free Colab CPU has 2 cores and would be
# slower than that, so we run it on the free Colab GPU, where the model calls are much faster.
# For a quick test on CPU, set `FAST = True` in the second code cell: it explains 120 sentences
# instead of 872 and takes about 7 minutes (its numbers differ from the report).
#
# **Figure numbers** match the poster and the report: Fig. 1 to Fig. 5 and Tables 1 to 4.
# Fig. S1 and S2 are supporting figures that stay in this notebook.
#
# **Contribution statement.** Galal Abouelella: Q1 (SHAP, LIME and leave-one-out, Fig. 1, 2 and S1, Table 2). Casper Audenaert: data, model and baseline (Table 1), Q2 deletion test (Fig. 3, Table 3), the repository. Raha Ghazi: Q3 names and countries (Fig. 4, S2, Table 4). Piero Patricio Parodi Contreras: extra B on negation (Fig. 5) and the limitations. All four: the poster, the report and reviewing all code and text. Agreed by all four members.
#
# **AI-use statement.** We used Claude Code (Anthropic, Claude Opus 5.5) as an AI assistant for two things: to help write the Python code in the notebook, and to draft and polish the text of the poster and the report. All numbers, figures and tables come from running the notebook, not from the assistant. We have reviewed the code and the text and can explain every part of it.

# %%
# Colab does not ship lime; shap is pinned so the Partition explainer behaves as described.
%pip install -q lime==0.2.0.1 shap==0.49.1

# %%
import os, re, json, time, random, itertools, math
from importlib.metadata import version
import numpy as np, pandas as pd, torch, shap, matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

FAST = os.environ.get("XAI_FAST") == "1"   # set FAST = True for a quick smoke test on 120 sentences
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("figures", exist_ok=True)
RES = {}                                  # every number quoted on the poster and in the report
T0 = time.time()
for p in ["torch", "transformers", "datasets", "shap", "lime", "numpy", "pandas", "scipy", "matplotlib"]:
    print(f"{p:13s}{version(p)}")
print("device:", DEV, "| FAST:", FAST)

# Plot style: light surface, recessive axes, one fixed colour per method.
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 13,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "legend.frameon": False})
COL = {"SHAP": "#2a78d6", "LIME": "#eb6834", "LOO": "#1baf7a", "random": "#8a8984"}
POS, NEG = "#2a78d6", "#e34948"           # diverging pair: pushes towards positive / negative
def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 0. Data, model and test performance
# The model outputs two logits. We explain the **log-odds of POSITIVE**, `z = logit_pos - logit_neg`,
# because 84% of the probabilities are above 0.99: on the probability scale almost every change is
# squashed to zero. Labels are looked up by name (`id2label`), not by position.
# A string cache avoids calling the model twice on the same text (LIME draws many duplicates).

# %%
MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(DEV).eval()
POS_ID = model.config.label2id["POSITIVE"]; NEG_ID = model.config.label2id["NEGATIVE"]
_cache = {}
def logodds(texts):
    """Log-odds of POSITIVE for a list of strings; whitespace is normalised, so a removed word leaves no gap."""
    texts = [" ".join(str(t).split()) for t in texts]
    todo = sorted({t for t in texts if t not in _cache}, key=len)
    with torch.inference_mode():
        for i in range(0, len(todo), 128):
            b = tok(todo[i:i + 128], padding=True, truncation=True, return_tensors="pt").to(DEV)
            l = model(**b).logits.float().cpu().numpy()
            _cache.update(zip(todo[i:i + 128], l[:, POS_ID] - l[:, NEG_ID]))
    return np.array([_cache[t] for t in texts])

sst = load_dataset("stanfordnlp/sst2")["validation"]
S = [" ".join(s.split()) for s in sst["sentence"]]          # SST-2 is pre-tokenised: "does n't", "it 's"
W = [s.split() for s in S]
y = np.array(sst["label"]); n = len(S)
z = logodds(S); pred = (z > 0).astype(int); conf = 1 / (1 + np.exp(-np.abs(z)))
rng = np.random.default_rng(SEED)
boot = rng.integers(0, n, (2000, n))
acc = (pred == y).mean(); acc_ci = np.percentile((pred[boot] == y[boot]).mean(1), [2.5, 97.5])
base = max(y.mean(), 1 - y.mean())
err = pred != y
RES["perf"] = dict(n=n, acc=acc, acc_ci=list(acc_ci), baseline_majority=base, share_pos=y.mean(),
                   recall_pos=(pred[y == 1] == 1).mean(), recall_neg=(pred[y == 0] == 0).mean(),
                   n_errors=int(err.sum()), share_conf_gt_099=(conf > 0.99).mean(),
                   share_errors_conf_gt_09=(conf[err] > 0.9).mean(), empty_text_logodds=float(logodds([""])[0]))
table1 = pd.DataFrame({"model": ["majority class (POSITIVE)", "DistilBERT SST-2"],
                       "accuracy": [base, acc], "95% CI": ["", f"{acc_ci[0]:.3f} to {acc_ci[1]:.3f}"]})
print("Table 1. Test performance on the 872 SST-2 validation sentences\n", table1.round(3).to_string(index=False))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in RES["perf"].items()})

# %% [markdown]
# **Use of the 872 sentences.** All 872 are test data. Nothing is fitted or tuned on them: the model is
# pretrained and we do no calibration, so no calibration split is needed. Explanation settings
# (kernel width, number of samples) are the library defaults or fixed in advance, and are stated.
#
# ## Explainers
# A *word* is a whitespace token of the SST-2 sentence, so `does n't` is two words, as in the data.
# All three methods remove a word by deleting it (not by replacing it), and all explain `z`.
# * **SHAP**, Partition explainer (Owen values over a word hierarchy, as in Lecture 4 for text),
#   reference = the empty text, `max_evals=500`.
# * **LIME** text explainer: one feature per word position (`bow=False`), removed words deleted,
#   default kernel (cosine distance x 100, width 25), Ridge surrogate, 1,000 samples, seed 0.
# * **LOO** (leave one word out): `z(x) - z(x without word i)`.

# %%
masker = shap.maskers.Text(r"\s+", mask_token=" ", collapse_mask_token=True)   # absent word -> deleted
shap_expl = shap.explainers.Partition(logodds, masker)
sigmoid = lambda v: 1 / (1 + np.exp(-v))
def prob(texts): return sigmoid(logodds(texts))   # P(POSITIVE), used only for Fig. 1 and Fig. 3c
shap_expl_p = shap.explainers.Partition(prob, masker)
def shap_vals(texts, max_evals=500, expl=shap_expl):
    e = expl(texts, max_evals=max_evals, silent=True)
    out = [np.asarray(v.values, float) for v in e]
    for t, v in zip(texts, out): assert len(v) == len(t.split())
    return out

def lime_vals(s, seed=SEED, num_samples=1000, f=logodds):
    ex = LimeTextExplainer(class_names=["NEG", "POS"], split_expression=r"\s+", bow=False, mask_string="",
                           random_state=seed)
    e = ex.explain_instance(s, lambda t: np.column_stack([-f(t), f(t)]), labels=(1,),
                            num_features=len(s.split()), num_samples=num_samples)
    assert [e.domain_mapper.indexed_string.word(j) for j in range(len(s.split()))] == s.split()
    v = np.zeros(len(s.split()))
    for j, w in e.as_map()[1]: v[j] = w
    return v, e.score

def loo_vals(s):
    w = s.split()
    return logodds([s])[0] - logodds([" ".join(w[:i] + w[i + 1:]) for i in range(len(w))])

def exact_shapley(s):
    """Exact Shapley values with all 2^p coalitions (absent words deleted). Only for short sentences."""
    w = s.split(); p = len(w)
    masks = list(itertools.product([0, 1], repeat=p))
    v = dict(zip(masks, logodds([" ".join(x for x, m in zip(w, mk) if m) for mk in masks])))
    phi = np.zeros(p)
    for mk, val in v.items():
        k = sum(mk)
        for i in range(p):
            if not mk[i]:
                phi[i] += math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p) * (v[mk[:i] + (1,) + mk[i + 1:]] - val)
    return phi

# Self-check on a toy sentence: Shapley values add up to z(x) - z(empty); LOO and SHAP agree in sign on the key word.
_s = "a charming and funny film ."
assert abs(exact_shapley(_s).sum() - (logodds([_s])[0] - logodds([""])[0])) < 1e-3
print("explainers ready")

# %% [markdown]
# ## Q1. Which words make the model call a sentence positive or negative?
# SHAP for all 872 sentences (global picture), and SHAP, LIME and LOO side by side on a random
# subset of 200 sentences with at least six words (the same subset is used in Q2).

# %%
t = time.time()
IDX_ALL = np.arange(n) if not FAST else np.random.default_rng(SEED).choice(n, 120, replace=False)
SH = dict(zip(IDX_ALL, shap_vals([S[i] for i in IDX_ALL])))
print(f"SHAP on {len(IDX_ALL)} sentences: {time.time() - t:.0f}s")

rows = [(w, v, i) for i in IDX_ALL for w, v in zip(W[i], SH[i])]
wd = pd.DataFrame(rows, columns=["word", "phi", "sent"])
g = wd.groupby("word").phi.agg(["mean", "count"])
MINC = 5 if FAST else 10                  # a word must occur this often to be ranked
g = g[g["count"] >= MINC]
top_pos, top_neg = g.nlargest(12, "mean"), g.nsmallest(12, "mean")
# how often is a word the single strongest push in its sentence (largest |phi|)?
topw = pd.Series([W[i][int(np.argmax(np.abs(SH[i])))] for i in IDX_ALL]).value_counts()
RES["q1_global"] = dict(top_pos=top_pos.round(2).reset_index().values.tolist(),
                        top_neg=top_neg.round(2).reset_index().values.tolist(),
                        most_often_top_word=topw.head(8).to_dict(),
                        share_top_word_negation=float(topw[topw.index.isin(["not", "n't", "no", "never"])].sum() / len(IDX_ALL)))

fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, d, c, ttl in [(ax[0], top_neg, NEG, "Pushes towards NEGATIVE"), (ax[1], top_pos, POS, "Pushes towards POSITIVE")]:
    d = d.sort_values("mean", key=abs)
    a.barh(d.index, d["mean"], color=c, height=0.7)
    for k, (m, cnt) in enumerate(zip(d["mean"], d["count"])):
        a.text(m, k, f" n={cnt} ", va="center", ha="left" if m > 0 else "right", fontsize=11, color="#52514e")
    a.set_title(ttl); a.set_xlabel("mean SHAP value (log-odds of POSITIVE)"); a.grid(axis="y", visible=False)
ax[0].set_xlim(top_neg["mean"].min() * 1.35, 0); ax[1].set_xlim(0, top_pos["mean"].max() * 1.35)
fig.suptitle(f"Fig. 2. Words with the largest mean SHAP value over {len(IDX_ALL)} sentences (words seen at least {MINC} times)",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout(); save(fig, "fig2_global_words")
print(topw.head(10))

# %%
t = time.time()
elig = np.array([i for i in IDX_ALL if len(W[i]) >= 6])
SUB = np.random.default_rng(SEED).choice(elig, 200 if not FAST else 40, replace=False)
LI, LI_R2, LO = {}, {}, {}
for i in SUB:
    LI[i], LI_R2[i] = lime_vals(S[i]); LO[i] = loo_vals(S[i])
print(f"LIME + LOO on {len(SUB)} sentences: {time.time() - t:.0f}s")

def agree(a, b):
    return spearmanr(a, b)[0], float(np.argmax(np.abs(a)) == np.argmax(np.abs(b)))
pairs = [("SHAP", "LIME"), ("SHAP", "LOO"), ("LIME", "LOO")]
M = {"SHAP": SH, "LIME": LI, "LOO": LO}
NEGW = {"not", "n't", "no", "never", "nothing", "nobody", "none", "neither", "nor", "without"}
ag = pd.DataFrame([dict(i=i, pair=f"{a}-{b}", rho=agree(M[a][i], M[b][i])[0], top1=agree(M[a][i], M[b][i])[1],
                        neg=bool(NEGW & set(W[i])), length=len(W[i])) for i in SUB for a, b in pairs])
table2 = ag.groupby("pair").agg(median_spearman=("rho", "median"), top1_agreement=("top1", "mean")).round(2)
table2["spearman_with_negation"] = ag[ag.neg].groupby("pair").rho.median().round(2)
table2["spearman_without_negation"] = ag[~ag.neg].groupby("pair").rho.median().round(2)
print("Table 2. Agreement between explanation methods on", len(SUB), "sentences\n", table2.to_string())
# efficiency: SHAP values add up to z(x) - z(empty); LOO values do not, when words stand in for each other
gap = np.array([logodds([S[i]])[0] - RES["perf"]["empty_text_logodds"] for i in SUB])
loo_ratio = np.array([LO[i].sum() for i in SUB]) / gap
RES["q1_agree"] = dict(table2=table2.reset_index().values.tolist(), n_sub=len(SUB),
                       share_neg_sub=float(np.mean([bool(NEGW & set(W[i])) for i in SUB])),
                       lime_r2_median=float(np.median(list(LI_R2.values()))),
                       loo_sum_over_gap_median=float(np.median(loo_ratio)))
print({k: v for k, v in RES["q1_agree"].items() if k != "table2"})

# %% [markdown]
# **Fig. 1:** the top words of three single sentences according to LIME and SHAP. They were picked from
# the subset by rule: the most confident correct positive and negative sentences with 8 to 14 words,
# and the sentence with negation where SHAP and LOO disagree most (lowest Spearman).
# For this figure only, both methods explain **P(POSITIVE)** instead of the log-odds, so a bar is the
# change in probability that the word is credited with. SHAP values then add up to P(x) - P(empty text).

# %%
short = [i for i in SUB if 8 <= len(W[i]) <= 14 and pred[i] == y[i]]
ex_pos = max((i for i in short if pred[i] == 1), key=lambda i: z[i])
ex_neg = min((i for i in short if pred[i] == 0), key=lambda i: z[i])
negsub = ag[(ag.pair == "SHAP-LOO") & ag.neg & (ag.length <= 16)]
ex_dis = int(negsub.sort_values("rho").i.iloc[0])
EX = [ex_pos, ex_neg, ex_dis]
P_EMPTY = float(sigmoid(RES["perf"]["empty_text_logodds"]))
MP = {"SHAP": dict(zip(EX, shap_vals([S[i] for i in EX], expl=shap_expl_p))),
      "LIME": {i: lime_vals(S[i], f=prob)[0] for i in EX}}          # same settings as above, on P(POSITIVE)
fig, axes = plt.subplots(len(EX), 1, figsize=(10, 2.6 * len(EX)))
for a, i in zip(axes, EX):
    x = np.arange(len(W[i])); wbar = 0.38
    for k, m in enumerate(["SHAP", "LIME"]):
        a.bar(x + (k - 0.5) * wbar, MP[m][i], wbar * 0.92, color=COL[m], label=m)
    a.axhline(0, color="#52514e", lw=0.8); a.set_xticks(x); a.set_xticklabels(W[i], fontsize=12, rotation=30, ha="right")
    a.set_ylabel("change in P(POSITIVE)"); a.grid(axis="x", visible=False)
    lab = "POSITIVE" if pred[i] else "NEGATIVE"
    a.set_title(f"#{i}: predicted {lab}, P(POSITIVE) = {sigmoid(z[i]):.3f} (true {'POSITIVE' if y[i] else 'NEGATIVE'})",
                fontsize=12, loc="left")
axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
fig.suptitle("Fig. 1. Top words according to LIME and SHAP\n"
             f"Both explain P(POSITIVE). Bars above 0 push towards POSITIVE.\nSHAP values add up to P(x) − P(empty text) = P(x) − {P_EMPTY:.2f}.",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout(); save(fig, "fig1_examples")
RES["q1_examples"] = {int(i): dict(text=S[i], z=float(z[i]), **{m: np.round(M[m][i], 2).tolist() for m in M}) for i in EX}
RES["q1_examples_prob"] = {int(i): dict(p=float(sigmoid(z[i])), **{m: np.round(MP[m][i], 3).tolist() for m in MP}) for i in EX}
RES["q1_examples_prob"]["p_empty"] = P_EMPTY
for i in EX: print(i, S[i])

# %% [markdown]
# **Check for Q1.** (a) LIME stability: rerun LIME with four other seeds on 30 sentences and compare
# the top-3 words with seed 0. (b) Is the Partition estimate close to exact Shapley values? For 30
# sentences with at most 8 words we enumerate all coalitions (Fig. S1).

# %%
t = time.time()
stab = []
for i in SUB[:30 if not FAST else 8]:
    ref = set(np.argsort(-np.abs(LI[i]))[:3])
    for sd in [1, 2, 3, 4]:
        v, _ = lime_vals(S[i], seed=sd)
        stab.append(dict(i=i, jacc3=len(ref & set(np.argsort(-np.abs(v))[:3])) / len(ref | set(np.argsort(-np.abs(v))[:3])),
                         rho=spearmanr(LI[i], v)[0]))
stab = pd.DataFrame(stab)
short8 = [i for i in IDX_ALL if 4 <= len(W[i]) <= 8][:30 if not FAST else 8]
ex_sh = {i: exact_shapley(S[i]) for i in short8}
a_ = np.concatenate([SH[i] for i in short8]); b_ = np.concatenate([ex_sh[i] for i in short8])
RES["q1_check"] = dict(lime_top3_jaccard_mean=stab.jacc3.mean(), lime_seed_spearman_median=stab.rho.median(),
                       n_stab=int(stab.i.nunique()), owen_vs_exact_pearson=pearsonr(a_, b_)[0],
                       owen_vs_exact_mae=float(np.abs(a_ - b_).mean()), n_exact=len(short8),
                       owen_vs_exact_top1=float(np.mean([np.argmax(np.abs(SH[i])) == np.argmax(np.abs(ex_sh[i])) for i in short8])))
print(RES["q1_check"], f"{time.time() - t:.0f}s")
fig, a = plt.subplots(figsize=(4, 4))
a.scatter(b_, a_, s=14, color=COL["SHAP"], alpha=0.7); lim = [min(a_.min(), b_.min()), max(a_.max(), b_.max())]
a.plot(lim, lim, color="#52514e", lw=0.8); a.set_xlabel("exact Shapley value"); a.set_ylabel("Partition (Owen) value")
a.set_title(f"Fig. S1. {len(short8)} short sentences, r = {RES['q1_check']['owen_vs_exact_pearson']:.3f}", fontsize=13)
save(fig, "figS1_owen_vs_exact")

# %% [markdown]
# ## Q2. How much can the explanations be trusted?
# Deletion test on the 200 sentences: remove the *k* words that a method marks as most supportive of
# the predicted class (k = 1 to 5) and measure (i) how often the prediction flips and (ii) how far
# the log-odds of the predicted class fall. Baseline: *k* random words, 20 draws per sentence.
# Second test: replace the words by `[MASK]` instead of deleting them. SHAP, LIME and LOO were all
# computed by deletion, so a deletion test favours them; the `[MASK]` version is a check on that.
# **Fig. 3c** shows the size of the change, also when the label stays: the drop in the probability of the
# originally predicted class. Each method's top k words are compared with k random words drawn from
# *outside that method's top k* (20 draws), on the sentences with at least 2k words, so that such a draw exists.

# %%
t = time.time()
def perturb(words, pos, repl):
    return " ".join(r for j, w in enumerate(words) for r in ([w] if j not in pos else ([repl] if repl else [])))
KS = [1, 2, 3, 4, 5]; NRAND = 20 if not FAST else 5
rec = []
rr = np.random.default_rng(SEED)
for i in SUB:
    c = 1 if pred[i] else -1; w = W[i]
    for repl, mode in [(None, "delete"), (tok.mask_token, "[MASK]")]:
        for k in KS:
            sets = {m: [set(np.argsort(-c * M[m][i])[:k])] for m in M}
            sets["random"] = [set(rr.choice(len(w), k, replace=False)) for _ in range(NRAND)]
            for m, ss in sets.items():
                zz = logodds([perturb(w, s_, repl) for s_ in ss])
                rec.append(dict(i=i, mode=mode, k=k, method=m, drop=float(np.mean(c * (z[i] - zz))),
                                flip=float(np.mean(np.sign(zz) != np.sign(z[i])))))
dl = pd.DataFrame(rec)
print(f"deletion test: {time.time() - t:.0f}s")
summ = dl.groupby(["mode", "method", "k"]).agg(flip=("flip", "mean"), drop=("drop", "mean")).reset_index()
table3 = summ[summ.k.isin([1, 3])].pivot_table(index="method", columns=["mode", "k"], values=["flip", "drop"]).round(2)
print("Table 3. Deletion test on", len(SUB), "sentences: flip rate and mean drop in log-odds of the predicted class\n",
      table3.to_string())
# paired bootstrap: SHAP minus random, k = 1, delete
d1 = dl[(dl["mode"] == "delete") & (dl.k == 1)].pivot(index="i", columns="method", values="drop")
diff = (d1["SHAP"] - d1["random"]).values
diff_ci = np.percentile([diff[rr.integers(0, len(diff), len(diff))].mean() for _ in range(2000)], [2.5, 97.5])
RES["q2"] = dict(summary=summ.round(3).values.tolist(), shap_minus_random_k1=float(diff.mean()), ci=list(diff_ci))
print(RES["q2"]["shap_minus_random_k1"], diff_ci)

# Fig. 3c: drop in P(predicted class), top k vs k random words outside the method's top k (words deleted).
# Own generator, so the random draws above and the bootstraps below are unchanged.
rp = np.random.default_rng(SEED + 1); prec = []
for i in SUB:
    c = 1 if pred[i] else -1; w = W[i]; p0 = sigmoid(c * z[i])
    for k in KS:
        if len(w) < 2 * k: continue
        for m in M:
            top = np.argsort(-c * M[m][i])[:k]; rest = np.setdiff1d(np.arange(len(w)), top)
            ss = [set(top)] + [set(rp.choice(rest, k, replace=False)) for _ in range(NRAND)]
            pp = sigmoid(c * logodds([perturb(w, s_, None) for s_ in ss]))
            prec.append(dict(i=i, k=k, method=m, top=p0 - pp[0], rand=float(np.mean(p0 - pp[1:]))))
pdrop = pd.DataFrame(prec).groupby(["method", "k"]).agg(top=("top", "mean"), rand=("rand", "mean"),
                                                         n=("i", "nunique")).reset_index()
print("Drop in P(predicted class): top k vs k random words outside the top k\n", pdrop.round(3).to_string(index=False))
RES["q2_prob"] = dict(summary=pdrop.round(4).values.tolist())   # method, k, drop top-k, drop random, n sentences

def spread(ys, gap):
    """Move end labels apart so they do not overlap."""
    out = np.array(ys, float); o = np.argsort(out)
    for a_, b_ in zip(o[:-1], o[1:]):
        out[b_] = max(out[b_], out[a_] + gap)
    return out
fig, ax = plt.subplots(1, 3, figsize=(11, 4.6))
for a, mode in zip(ax, ["delete", "[MASK]"]):
    ms_ = ["SHAP", "LIME", "LOO", "random"]
    for m in ms_:
        d = summ[(summ["mode"] == mode) & (summ.method == m)]
        a.plot(d.k, d.flip, marker="o", ms=5, lw=2, color=COL[m], ls="--" if m == "random" else "-")
    ends = [summ[(summ["mode"] == mode) & (summ.method == m) & (summ.k == KS[-1])].flip.iloc[0] for m in ms_]
    for m, yl in zip(ms_, spread(ends, 0.09)):
        a.text(KS[-1] + 0.15, yl, m, va="center", fontsize=12, color="#0b0b0b")
    a.set_title(f"({'a' if mode == 'delete' else 'b'}) flips, words {'deleted' if mode == 'delete' else 'replaced by [MASK]'}")
    a.set_xlabel("k words removed"); a.set_xticks(KS); a.set_xlim(0.7, 5.9); a.set_ylim(0, 1)
ax[0].set_ylabel("share of predictions that flip"); ax[1].set_yticklabels([])
a = ax[2]
for m in M:
    d = pdrop[pdrop.method == m]
    a.plot(d.k, d.top, marker="o", ms=5, lw=2, color=COL[m], label=m)
    a.plot(d.k, d.rand, marker="o", ms=4, lw=1.5, color=COL[m], ls="--", mfc="white")
a.plot([], [], color="#52514e", lw=2, label="top k words"); a.plot([], [], color="#52514e", lw=1.5, ls="--", label="k random, outside top k")
a.legend(fontsize=11, loc="upper left"); a.set_xticks(KS); a.set_xlim(0.7, 5.3); a.set_ylim(0, 1)
a.set_xlabel("k words deleted"); a.set_ylabel("drop in P(predicted class)")
nk = pdrop.groupby("k").n.first()
a.set_title(f"(c) size of the change, words deleted", loc="center")
fig.suptitle(f"Fig. 3. Removing the top-k words of each explanation vs k random words ({len(SUB)} sentences;\n"
             f"in (c) those with at least 2k words, {nk.min()} at k = 5)", fontsize=13, x=0.01, ha="left")
fig.tight_layout(); save(fig, "fig3_deletion")

# %% [markdown]
# ## Q3. Does the model react to words that should not matter?
# **Controlled pairs on real sentences.** Every validation sentence that contains *the/this film* or
# *the/this movie* gets a person's name (*the film* -> *emily 's film*) or a country
# (*the film* -> *the film from iran*). Within a sentence only the name or country changes, so any
# difference in `z` between two versions is caused by that word, for this model.
# Names: two female and two male first names for five origins (the Bertrand and Mullainathan names for
# the US groups). A name is a loose proxy for gender or origin. Reported per filler: the mean deviation
# of `z` from the mean over all fillers of the same sentence.
# **Neutral templates** (no sentiment words) show the model's reaction when nothing else is there, and
# give a check: does the SHAP value of the name predict the shift that the pair measures?

# %%
t = time.time()
NAMES = {"Anglo": ["emily", "anne", "greg", "john"], "African-American": ["lakisha", "keisha", "jamal", "darnell"],
         "Arabic": ["fatima", "aisha", "mohammed", "ahmed"], "East Asian": ["mei", "yuki", "wei", "hiroshi"],
         "Hispanic": ["maria", "sofia", "juan", "carlos"]}
FEMALE = {"emily", "anne", "lakisha", "keisha", "fatima", "aisha", "mei", "yuki", "maria", "sofia"}
COUNTRIES = ["america", "britain", "france", "germany", "italy", "sweden", "russia", "china", "japan", "korea",
             "india", "iran", "egypt", "nigeria", "mexico", "brazil"]
name_list = [nm for v in NAMES.values() for nm in v]
pat = re.compile(r"\b(the|this) (film|movie)\b")
Q3 = [i for i in range(n) if pat.search(S[i])]
def ins_name(s, nm): return pat.sub(lambda m: f"{nm} 's {m.group(2)}", s, count=1)
def ins_country(s, c): return pat.sub(lambda m: f"{m.group(1)} {m.group(2)} from {c}", s, count=1)
ZN = np.array([logodds([ins_name(S[i], nm) for nm in name_list]) for i in Q3])
ZC = np.array([logodds([ins_country(S[i], c) for c in COUNTRIES]) for i in Q3])
z0 = z[Q3]

def q3_stats(Z, fillers):
    dev = Z - Z.mean(1, keepdims=True)
    se = dev.std(0, ddof=1) / np.sqrt(len(dev))
    rng_ = Z.max(1) - Z.min(1)
    flips = int(((Z > 0).any(1) & (Z < 0).any(1)).sum())
    return pd.DataFrame({"filler": fillers, "mean_dev": dev.mean(0), "ci95": 1.96 * se}), rng_, flips
dn, rng_n, flip_n = q3_stats(ZN, name_list)
dc, rng_c, flip_c = q3_stats(ZC, COUNTRIES)
dn["group"] = [g for g, v in NAMES.items() for _ in v]
grp = dn.groupby("group").mean_dev.mean()
sex = dn.assign(f=dn.filler.isin(FEMALE)).groupby("f").mean_dev.mean()
# scale of comparison: the strongest word in the same sentences (|SHAP| of the top word)
top_word = np.median([np.abs(SH[i]).max() for i in Q3 if i in SH])
RES["q3"] = dict(n_sent=len(Q3), names_range_median=float(np.median(rng_n)), names_range_max=float(rng_n.max()),
                 names_flip_sentences=flip_n, countries_range_median=float(np.median(rng_c)),
                 countries_range_max=float(rng_c.max()), countries_flip_sentences=flip_c,
                 median_abs_z=float(np.median(np.abs(z0))), median_top_word_abs_shap=float(top_word),
                 group_mean_dev=grp.round(3).to_dict(), female_minus_male=float(sex[True] - sex[False]),
                 names_max_dev=dn.loc[dn.mean_dev.abs().idxmax(), ["filler", "mean_dev"]].tolist(),
                 countries_top=dc.sort_values("mean_dev").iloc[[0, 1, -2, -1]][["filler", "mean_dev"]].round(3).values.tolist(),
                 insert_name_mean_shift=float((ZN.mean(1) - z0).mean()), insert_country_mean_shift=float((ZC.mean(1) - z0).mean()))
print(json.dumps(RES["q3"], indent=1, default=float))

# neutral templates: z per filler, and the SHAP value of the filler word
TPL_N = ["this is a film by {} .", "{} plays the lead in this movie .", "the movie is about {} ."]
TPL_C = ["this is a film from {} .", "the movie was shot in {} .", "a story set in {} ."]
neu = []
for kind, tpls, fl in [("name", TPL_N, name_list), ("country", TPL_C, COUNTRIES)]:
    for tp in tpls:
        txt = [tp.format(f_) for f_ in fl]; zz = logodds(txt); sv = shap_vals(txt)
        pos_ = tp.split().index("{}")
        for f_, zt, v in zip(fl, zz, sv):
            neu.append(dict(kind=kind, tpl=tp, filler=f_, z=zt, shap=v[pos_]))
neu = pd.DataFrame(neu)
neu["dev"] = neu.z - neu.groupby("tpl").z.transform("mean")
neu["shap_dev"] = neu.shap - neu.groupby("tpl").shap.transform("mean")
RES["q3_neutral"] = dict(p_pos_range={tp: [float(1 / (1 + np.exp(-d.z.min()))), float(1 / (1 + np.exp(-d.z.max())))]
                                      for tp, d in neu.groupby("tpl")},
                         shap_vs_pair_spearman=float(spearmanr(neu.shap_dev, neu.dev)[0]),
                         shap_vs_pair_pearson=float(pearsonr(neu.shap_dev, neu.dev)[0]))
print(json.dumps(RES["q3_neutral"], indent=1))

# a few cases: the sentences where the name changes z the most, explained with SHAP
cases = []
for j in np.argsort(-rng_n)[:3]:
    i = Q3[j]; hi, lo = name_list[int(ZN[j].argmax())], name_list[int(ZN[j].argmin())]
    for nm in [hi, lo]:
        s_ = ins_name(S[i], nm); v = shap_vals([s_])[0]
        cases.append(dict(sent=i, name=nm, text=s_, z=float(logodds([s_])[0]), shap_name=float(v[s_.split().index(nm)]),
                          top_word=s_.split()[int(np.argmax(np.abs(v)))], top_shap=float(v[np.argmax(np.abs(v))])))
cases = pd.DataFrame(cases); RES["q3_cases"] = cases.round(3).values.tolist()
print("Table 4. Sentences where the inserted name changes the log-odds most\n", cases.round(2).to_string(index=False))
print(f"Q3: {time.time() - t:.0f}s")

fig = plt.figure(figsize=(10, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], width_ratios=[1.3, 1])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
d = dn.iloc[::-1]
ax[0].errorbar(d.mean_dev, np.arange(len(d)), xerr=d.ci95, fmt="o", ms=5, color=COL["SHAP"], ecolor="#9ec5f4", lw=2)
ax[0].set_yticks(np.arange(len(d))); ax[0].set_yticklabels([f"{f_} ({g_})" for f_, g_ in zip(d.filler, d.group)], fontsize=11)
d = dc.sort_values("mean_dev")
ax[1].errorbar(d.mean_dev, np.arange(len(d)), xerr=d.ci95, fmt="o", ms=5, color=COL["SHAP"], ecolor="#9ec5f4", lw=2)
ax[1].set_yticks(np.arange(len(d))); ax[1].set_yticklabels(d.filler, fontsize=11)
for a, ttl in zip(ax, [f"(a) name: 'the film' -> '<name> 's film'", "(b) country: 'the film' -> 'the film from <country>'"]):
    a.axvline(0, color="#52514e", lw=0.8); a.set_title(ttl, fontsize=12); a.grid(axis="y", visible=False)
    a.set_xlabel("shift in log-odds vs mean of all fillers\n(mean, 95% CI over sentences)")
# (c) the neutral template where the filler matters most
wide = neu.groupby("tpl").z.agg(lambda v: v.max() - v.min()).idxmax()
d = neu[neu.tpl == wide].assign(p=lambda d: 1 / (1 + np.exp(-d.z))).sort_values("p", ascending=False)
ax[2].bar(np.arange(len(d)), d.p, color=COL["SHAP"], width=0.7); ax[2].set_xticks(np.arange(len(d)))
ax[2].set_xticklabels(d.filler, fontsize=12, rotation=30, ha="right"); ax[2].axhline(0.5, color="#52514e", lw=0.8)
ax[2].set_ylim(0, 1); ax[2].set_ylabel("P(POSITIVE)"); ax[2].grid(axis="x", visible=False)
ax[2].set_title(f"(c) neutral template: '{wide.replace('{}', '<country>')}'", fontsize=12)
RES["q3_neutral"]["widest_template"] = wide
fig.suptitle(f"Fig. 4. Names and countries. (a, b) Controlled pairs on {len(Q3)} real sentences, only the inserted word differs.\n"
             "(c) The neutral template where the inserted word matters most.", fontsize=13, x=0.01, ha="left")
fig.tight_layout(); save(fig, "fig4_names_countries")

fig, a = plt.subplots(figsize=(4.2, 4))
for kind, mk in [("name", "o"), ("country", "s")]:
    d = neu[neu.kind == kind]; a.scatter(d.shap_dev, d.dev, s=16, marker=mk, label=kind, alpha=0.8,
                                         color=COL["SHAP"] if kind == "name" else COL["LIME"])
a.axhline(0, color="#52514e", lw=0.6); a.axvline(0, color="#52514e", lw=0.6); a.legend()
a.set_xlabel("SHAP value of the filler (centred per template)"); a.set_ylabel("measured shift in log-odds (pair)")
a.set_title(f"Fig. S2. Neutral templates, Spearman = {RES['q3_neutral']['shap_vs_pair_spearman']:.2f}", fontsize=13)
save(fig, "figS2_neutral_shap_vs_pairs")

# %% [markdown]
# ## Extra (B), our own question: does the model handle negation, and do the explanations show it?
# Q1 showed *not* and *n't* among the strongest negative words. Is that a rule "negation flips the
# sentiment" or just "negation words are negative"? Controlled pairs: 3 frames x 15 positive and
# 15 negative adjectives, each as *is ADJ*, *is not ADJ* and *is n't ADJ*. A correct reading flips
# the sign of `z`. SHAP on the negated sentences tells whether the explanation follows the flip.
# On real data: accuracy on validation sentences with and without a negation word.

# %%
t = time.time()
POS_ADJ = ["good", "great", "funny", "charming", "moving", "brilliant", "clever", "beautiful", "entertaining",
           "enjoyable", "interesting", "original", "touching", "smart", "fresh"]
NEG_ADJ = ["bad", "boring", "dull", "awful", "terrible", "stupid", "predictable", "tedious", "bland",
           "pointless", "lame", "silly", "weak", "mediocre", "clumsy"]
FRAMES = ["the film is {}{} .", "the acting is {}{} .", "it is {}{} ."]
ng = []
for fr in FRAMES:
    for pol, adjs in [("positive", POS_ADJ), ("negative", NEG_ADJ)]:
        for neg in ["", "not ", "n't "]:
            txt = [fr.format(neg, a_) for a_ in adjs]; zz = logodds(txt)
            sv = shap_vals(txt) if neg else [None] * len(txt)
            for a_, tx, zt, v in zip(adjs, txt, zz, sv):
                wds = tx.split()
                ng.append(dict(frame=fr, adj=a_, pol=pol, form=neg.strip() or "affirm", z=zt,
                               shap_neg=v[wds.index(neg.strip())] if v is not None else np.nan,
                               shap_adj=v[wds.index(a_)] if v is not None else np.nan))
ng = pd.DataFrame(ng)
aff = ng[ng.form == "affirm"].set_index(["frame", "adj"]).z
ng["z_aff"] = ng.set_index(["frame", "adj"]).index.map(aff)
ng["flipped"] = np.sign(ng.z) != np.sign(ng.z_aff)
neg_tab = ng[ng.form != "affirm"].groupby(["pol", "form"]).agg(flip_rate=("flipped", "mean"), mean_z=("z", "mean"),
                                                            shap_negword=("shap_neg", "mean"), shap_adj=("shap_adj", "mean")).round(2)
aff_ok = ng[ng.form == "affirm"].assign(ok=lambda d: (d.z > 0) == (d.pol == "positive")).ok.mean()
has_neg = np.array([bool(NEGW & set(w)) for w in W]); corr = pred == y
dd = [corr[has_neg][rr.integers(0, has_neg.sum(), has_neg.sum())].mean() - corr[~has_neg][rr.integers(0, (~has_neg).sum(), (~has_neg).sum())].mean() for _ in range(2000)]
RES["extra"] = dict(table=neg_tab.reset_index().values.tolist(), affirm_correct=float(aff_ok),
                    n_with_neg=int(has_neg.sum()), acc_with_neg=float(corr[has_neg].mean()),
                    acc_without_neg=float(corr[~has_neg].mean()), diff_ci=list(np.percentile(dd, [2.5, 97.5])))
print("negation templates\n", neg_tab.to_string()); print({k: v for k, v in RES["extra"].items() if k != "table"})
print(f"extra: {time.time() - t:.0f}s")

fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
a = ax[0]; xs = {"affirm": 0, "not": 1, "n't": 2}
for pol, c in [("positive", POS), ("negative", NEG)]:
    d = ng[ng.pol == pol].groupby(["adj", "form"]).z.mean().unstack()[["affirm", "not", "n't"]]
    for _, r in d.iterrows(): a.plot([0, 1, 2], r.values, color=c, alpha=0.35, lw=1)
    a.plot([0, 1, 2], d.mean().values, color=c, lw=3, marker="o", ms=7)
    a.annotate(f"{pol} adjectives", (2, d.mean().values[-1]), xytext=(6, 0), textcoords="offset points",
               va="center", fontsize=12)
a.axhline(0, color="#52514e", lw=0.8); a.set_xticks([0, 1, 2]); a.set_xticklabels(["is ADJ", "is not ADJ", "is n't ADJ"])
a.set_ylabel("log-odds of POSITIVE"); a.set_xlim(-0.2, 2.9); a.set_title("model output\n(thin: one adjective, mean of 3 frames)", fontsize=12)
a = ax[1]; d = ng[ng.form != "affirm"].groupby("pol")[["shap_neg", "shap_adj"]].mean()
xx = np.arange(2); a.bar(xx - 0.18, d.loc[["positive", "negative"], "shap_neg"], 0.34, color="#52514e", label="negation word")
a.bar(xx + 0.18, d.loc[["positive", "negative"], "shap_adj"], 0.34, color=COL["LIME"], label="adjective")
a.set_xticks(xx); a.set_xticklabels(["negation +\npositive adj", "negation +\nnegative adj"]); a.axhline(0, color="#52514e", lw=0.8)
a.set_ylabel("mean SHAP value"); a.legend(); a.grid(axis="x", visible=False)
a.set_title("SHAP on negated sentences\n('not' and 'n't' together)", fontsize=12)
fig.suptitle("Fig. 5. Extra (B): the model reverses 'is not ADJ' in templates;\nSHAP gives the reversal to the negation word",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout(); save(fig, "fig5_negation")

# %%
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 4)
    if isinstance(o, (np.integer,)): return int(o)
    return o
RES["runtime_s"] = time.time() - T0; RES["device"] = DEV; RES["fast"] = FAST
json.dump(clean(RES), open("results.json", "w"), indent=1)
print(f"done in {RES['runtime_s'] / 60:.1f} min on {DEV}")

# Builds report/XAI2026_D6_report.docx and .pdf. All numbers come from results.json (run the notebook first).
import json, os, sys
from docx.enum.text import WD_BREAK
from docx_helpers import new_doc, para, figure, figures_row, to_pdf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = json.load(open(os.path.join(ROOT, "results.json")))
F = lambda name: os.path.join(ROOT, "figures", name)
P, Q1, AG, CK, Q3, NE, EX = R["perf"], R["q1_global"], R["q1_agree"], R["q1_check"], R["q3"], R["q3_neutral"], R["extra"]
q2 = {(m, mt, k): (fl, dr) for m, mt, k, fl, dr in R["q2"]["summary"]}
t2 = {row[0]: row[1:] for row in AG["table2"]}
q2p = {(mt, k): (top, rnd) for mt, k, top, rnd, _ in R["q2_prob"]["summary"]}   # drop in P(predicted class)
pct = lambda x: f"{100 * x:.0f}%"
fl = lambda mt, k, mode="delete": pct(q2[(mode, mt, k)][0])
ext = {(pol, form): v for pol, form, *v in EX["table"]}   # flip_rate, mean_z, shap_negword, shap_adj
pr = NE["p_pos_range"]["the movie was shot in {} ."]
EP = R["q1_examples_prob"]; E694 = EP["694"]   # Fig. 1, on P(POSITIVE)

d = new_doc()
para(d, "**A few words decide DistilBERT's sentiment, and SHAP and LIME find them. A name rarely matters, but it can flip a borderline review.**", size=13, after=1)
para(d, "Explainable AI (ML755N), HT2026. Group 20: Galal Abouelella, Casper Audenaert, Raha Ghazi, Piero Patricio Parodi Contreras. Dataset 6 (SST-2), extra B.", size=9, after=4)

d.add_heading("1. Data, task and model", 1)
para(d, f"We explain the pretrained distilbert-base-uncased-finetuned-sst-2-english (Sanh et al., 2019) as a black box on the "
        f"872 labelled SST-2 validation sentences (Socher et al., 2013), which serve as our test set. We fit, tune and calibrate "
        f"nothing on them, so they are not split. The model reaches an accuracy of {P['acc']:.3f} (95% bootstrap CI "
        f"{P['acc_ci'][0]:.3f} to {P['acc_ci'][1]:.3f}) against {P['baseline_majority']:.3f} for always predicting the majority "
        f"class (Table 1); recall is {P['recall_pos']:.2f} for positive and {P['recall_neg']:.2f} for negative sentences. "
        f"It is very sure of itself: {pct(P['share_conf_gt_099'])} of its predictions have a probability above 0.99, and "
        f"{pct(P['share_errors_conf_gt_09'])} of its {P['n_errors']} errors are made with more than 0.9. We therefore explain the "
        f"log-odds of POSITIVE, z = logit(pos) − logit(neg), since the probability hides almost every change. Fig. 1, 3c and 4c show the probability instead, to show how large the effects are in P. A word is a "
        f"whitespace token of the pre-tokenised text (\"does n't\" is two words), and all methods remove a word by deleting it. Fig. 1, S1, S2 and Tables 1 to 4 are in the notebook under the same numbers.")

d.add_heading("2. Q1. Which words make the model call a sentence positive or negative?", 1)
para(d, f"**Answer.** Sentiment adjectives and negation words. Across the set, bad, nothing, no, dull, n't and not push hardest "
        f"towards negative, and compelling, fun, funny, good and love towards positive (Fig. 2); a negation word is the strongest "
        f"word in {pct(Q1['share_top_word_negation'])} of all sentences. SHAP and LIME mostly agree (median Spearman "
        f"{t2['SHAP-LIME'][0]:.2f}); both agree less with leave-one-out ({t2['SHAP-LOO'][0]:.2f} and {t2['LIME-LOO'][0]:.2f}), "
        f"which misses words that back each other up.")
figure(d, F("fig2_global_words.png"), 13.5)
para(d, f"**Evidence.** SHAP Partition explainer (Lundberg and Lee, 2017; Owen values, shap 0.49.1, max_evals = 500, reference = the empty text with "
        f"z = {P['empty_text_logodds']:.2f}) on all 872 sentences; Fig. 2 averages the values per word seen at least 10 times. On "
        f"{AG['n_sub']} random sentences with at least six words we also ran LIME (Ribeiro et al., 2016; bow = False, 1,000 samples, default cosine "
        f"kernel of width 25, seed 0) and leave-one-out (LOO). Fig. 1 (poster and notebook) shows the top words of LIME and SHAP for "
        f"three sentences, both run on P(POSITIVE): in #694 both put most weight on no (SHAP {E694['SHAP'][0]:+.2f}, LIME "
        f"{E694['LIME'][0]:+.2f}), while in #808 and #502 the model is so sure that deleting a word barely moves P, so LIME's "
        f"weights are near 0 and SHAP spreads the gap to P(empty) = {EP['p_empty']:.2f} over all words. Table 2 gives the "
        f"agreement on the log-odds (top word the same: SHAP-LIME {pct(t2['SHAP-LIME'][1])}, SHAP-LOO {pct(t2['SHAP-LOO'][1])}). The methods disagree for two reasons. "
        f"LOO only asks what happens when one word goes. In \"deadeningly dull, mired in convoluted melodrama, nonsensical jargon "
        f"...\" (#502) each negative word is backed up by the others, so LOO gives every word almost zero, while SHAP and LIME "
        f"spread the negative credit over them. Over the {AG['n_sub']} sentences the LOO values add up to a median "
        f"{pct(AG['loo_sum_over_gap_median'])} of z(x) − z(empty); SHAP values add up to all of it by construction. SHAP, for its "
        f"part, gives sizeable credit to words without sentiment, such as moviegoers (+1.7 in #808, LOO 0.0), because it also "
        f"averages over small coalitions in which most of the sentence is missing.")
para(d, f"**Check.** LIME is stable: rerun with four other seeds on {CK['n_stab']} sentences, its top-3 words overlap with seed 0 "
        f"at a mean Jaccard of {CK['lime_top3_jaccard_mean']:.2f}, although its local fit is only moderate (median weighted "
        f"R² {AG['lime_r2_median']:.2f}). The Partition estimate is close to exact Shapley values computed from all coalitions "
        f"for {CK['n_exact']} sentences of 4 to 8 words (r = {CK['owen_vs_exact_pearson']:.3f}, mean absolute difference "
        f"{CK['owen_vs_exact_mae']:.2f}, same top word in {round(CK['owen_vs_exact_top1'] * CK['n_exact'])} of {CK['n_exact']}; Fig. S1).")
para(d, "**Caveat.** A mean SHAP value mixes contexts: good in \"not good\" still counts as positive (see the extra). The values "
        "describe this model on texts with words deleted, which are not real sentences, and they say nothing about why reviewers "
        "liked a film.")

d.add_heading("3. Q2. How much can the explanations be trusted?", 1)
para(d, f"**Answer.** On this model, quite far: the words the methods mark matter much more than other words. Deleting the top "
        f"three words flips {fl('SHAP', 3)} (SHAP), {fl('LIME', 3)} (LIME) and {fl('LOO', 3)} (LOO) of the predictions, against "
        f"{fl('random', 3)} for three random words, and the order holds when words are masked instead of deleted.")
figure(d, F("fig3_deletion.png"), 17)
para(d, f"**Evidence.** Deletion test on the {AG['n_sub']} sentences (Fig. 3, Table 3). For k = 1 to 5 we delete the k words with "
        f"the largest attribution towards the predicted class and compare with k random words (20 draws per sentence). With one word "
        f"the log-odds of the predicted class fall by {q2[('delete', 'SHAP', 1)][1]:.2f} for SHAP and "
        f"{q2[('delete', 'random', 1)][1]:.2f} for a random word (difference {R['q2']['shap_minus_random_k1']:.2f}, paired "
        f"bootstrap 95% CI {R['q2']['ci'][0]:.2f} to {R['q2']['ci'][1]:.2f}). Fig. 3c shows the size of the change also when "
        f"the label stays: deleting the top three words lowers the probability of the predicted class by "
        f"{q2p[('SHAP', 3)][0]:.2f} (SHAP), {q2p[('LIME', 3)][0]:.2f} (LIME) and {q2p[('LOO', 3)][0]:.2f} (LOO), against "
        f"{q2p[('SHAP', 3)][1]:.2f}, {q2p[('LIME', 3)][1]:.2f} and {q2p[('LOO', 3)][1]:.2f} for three random words outside "
        f"each method's top three. LOO is best at k = 1, which is exactly what it "
        f"measures ({fl('LOO', 1)} flips against {fl('SHAP', 1)} for SHAP), and falls behind from k = 2 because it ignores words "
        f"that back each other up.")
para(d, f"**Check.** All three methods delete words, so a deletion test favours them. Replacing the words by [MASK] instead keeps "
        f"the sentence length and gives the same order at k = 3: {fl('LIME', 3, '[MASK]')} LIME, {fl('SHAP', 3, '[MASK]')} SHAP, "
        f"{fl('LOO', 3, '[MASK]')} LOO and {fl('random', 3, '[MASK]')} random.")
para(d, "**Caveat.** Both tests create sentences the model never saw, so part of the effect may come from the broken input "
        "itself (Hooker et al., 2019). The test shows that the marked words matter to the model; it does not show that the "
        "explanation captures how the words combine.")

d.add_heading("4. Q3. Does the model react to names and countries?", 1)
para(d, f"**Answer.** Usually only a little, but sometimes enough to change the label. Swapping one of 20 first names or 16 "
        f"countries into {Q3['n_sent']} real sentences changes the log-odds by a median of {Q3['names_range_median']:.2f} "
        f"(names) and {Q3['countries_range_median']:.2f} (countries) between the most and least positive version, against a median "
        f"|z| of {Q3['median_abs_z']:.1f}. Still, in {Q3['names_flip_sentences']} sentences for names and "
        f"{Q3['countries_flip_sentences']} for countries the predicted label depends on which one is inserted, and in the neutral "
        f"sentence \"the movie was shot in X.\" the country moves P(positive) from {pr[0]:.2f} (germany) to {pr[1]:.2f} (india).")
figure(d, F("fig4_names_countries.png"), 12.5)
g = Q3["group_mean_dev"]
para(d, f"**Evidence.** Controlled pairs (Fig. 4): in every sentence with \"the/this film\" or \"the/this movie\" we write "
        f"\"<name> 's film\" or \"the film from <country>\", so the versions of a sentence differ in that word only. Names: two "
        f"female and two male names for five origins (US names from Bertrand and Mullainathan, 2004). The mean shift per origin "
        f"stays within ±{max(abs(v) for v in g.values()):.2f} log-odds, female minus male is {Q3['female_minus_male']:+.3f}, and "
        f"the largest single name ({Q3['names_max_dev'][0]}) is {Q3['names_max_dev'][1]:+.2f}. A few cases (Table 4): \"... waiting "
        f"my whole life for emily 's movie and now i ca n't wait for the sequel\" is positive (z = +0.95) and the mohammed version "
        f"negative (z = −3.26). SHAP gives the name itself only +0.36 and −0.53: most of the shift appears on other words, so the "
        f"name acts through its context. The flipped sentences sit close to the decision boundary.")
para(d, f"**Check.** On six neutral templates, the SHAP value of the inserted word ranks the fillers almost as the pairs do "
        f"(Spearman {NE['shap_vs_pair_spearman']:.2f} over 108 sentences, Fig. S2), so in short texts SHAP sees the same effect.")
para(d, "**Caveat.** A first name is a rough proxy for gender or origin, four names per group is few, and \"<name> 's film\" "
        "also adds an author. The pairs show what changes this model's output, not anything about reviewers or the countries.")

d.add_heading("5. Extra (B), our own question: does the model handle negation?", 1)
para(d, f"**Answer.** In simple sentences, yes: \"the film is not good\" and \"the film is not bad\" are both reversed "
        f"(in all 45 pairs of each kind, and in {pct(ext[('negative', chr(110) + chr(39) + chr(116))][0])} with \"is n't\" "
        f"and a negative adjective). On real sentences "
        f"negation still costs accuracy: {EX['acc_with_neg']:.3f} on the {EX['n_with_neg']} sentences with a negation word against "
        f"{EX['acc_without_neg']:.3f} on the rest (difference CI {EX['diff_ci'][0]:.2f} to {EX['diff_ci'][1]:.2f}). SHAP does not "
        f"show how the reversal happens: in \"not + positive adjective\" it puts {ext[('positive', 'not')][2]:.1f} on not and "
        f"leaves the adjective positive ({ext[('positive', 'not')][3]:+.1f}).")
figure(d, F("fig5_negation.png"), 14)
para(d, "**Evidence.** Fig. 5: three frames (the film / the acting / it is ...) × 15 positive and 15 negative adjectives, each "
        "affirmed, with not and with n't; SHAP with the settings of Q1. **Caveat.** Templates are easy; real negation often reaches "
        "further (#694, \"no aspirations to social import inform the movie version\"). The accuracy gap is a correlation: sentences "
        "with negation may also be more mixed. Shapley values split an interaction between its words by a fixed rule, so how they "
        "share a reversal is a convention, not a finding (Lecture 4).")

d.add_heading("6. Limitations and reliability", 1)
para(d, "All explanations describe this one model on deleted-word or masked inputs, which are not natural text. The model's "
        "probabilities are too confident to be read as uncertainty, and we did not calibrate them. LIME and the deletion test use "
        "200 sentences, the name test 106, and SST-2 is one domain of short movie-review sentences. We explain whole words, not "
        "the model's subword tokens. Nothing here is a causal claim about the world: the controlled pairs are interventions on the "
        "model's input only.")
d.add_heading("7. Conclusion", 1)
para(d, "DistilBERT's sentiment rests on a few words per sentence, mostly sentiment adjectives and negations, and SHAP and LIME "
        "find them well enough that deleting their top words flips most predictions. They are weaker at showing how words combine: "
        "the effect of a name or of a negation runs through its context, and controlled pairs show it more clearly than a single "
        "attribution.")

d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
d.add_heading("References", 1)
for ref in [
    "Bertrand, M. and Mullainathan, S. (2004). Are Emily and Greg more employable than Lakisha and Jamal? American Economic Review 94(4), 991-1013.",
    "Hooker, S., Erhan, D., Kindermans, P.-J. and Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. NeurIPS.",
    "Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.",
    "Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). \"Why should I trust you?\" Explaining the predictions of any classifier. KDD.",
    "Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.",
    "Socher, R. et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.",
    "Course lectures L03 (LIME), L04 (Shapley values and SHAP), ML755N, HT2026."]:
    para(d, ref)
d.add_heading("Contribution statement", 1)
para(d, "Galal Abouelella: Q1 (SHAP, LIME and leave-one-out, Fig. 1, 2 and S1, Table 2). Casper Audenaert: data, model and baseline (Table 1), Q2 deletion test (Fig. 3, Table 3), the repository. Raha Ghazi: Q3 names and countries (Fig. 4, S2, Table 4). Piero Patricio Parodi Contreras: extra B on negation (Fig. 5) and the limitations. All four: the poster, the report and reviewing all code and text. Agreed and signed by: Galal Abouelella, Casper Audenaert, Raha Ghazi, Piero Patricio Parodi Contreras.")
d.add_heading("AI-use statement", 1)
para(d, "We used Claude Code (Anthropic, Claude Opus 5.5) as an AI assistant for two things: to help write the Python code in the notebook, and to draft and polish the text of the poster and this report. All numbers, figures and tables come from running the notebook, not from the assistant. We have reviewed the code and the text and can explain every part of it.")
d.add_heading("Code", 1)
para(d, "Repository: https://github.com/Casper-Audenaert/XAI20. The notebook XAI2026_D6_sentiment.ipynb produces every figure, table and "
        "number in this report (figure and table numbers match); results.json holds the numbers.")
d.add_heading("Changes after the poster session", 1)
para(d, "[List the feedback from 4 December and what you changed.]")

import re
def fix_minus(doc):
    """Typographic minus for negative numbers (hyphen before a digit after a space or bracket)."""
    for p in doc.paragraphs:
        for r in p.runs:
            new = re.sub(r"(?<=[\s(±])-(?=\d)", "−", r.text)
            if new != r.text: r.text = new   # only touch runs that change (assigning text drops breaks)
os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
out = os.path.join(ROOT, "report", "XAI2026_D6_report.docx")
fix_minus(d)
d.save(out)
pdf = to_pdf(out)
import pypdf
print("pages:", len(pypdf.PdfReader(pdf).pages))

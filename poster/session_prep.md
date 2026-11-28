# Poster session prep (Fri 4 Dec, 15 minutes per group)

Every member answers one question on their own part and one on a part the teacher picks, so everyone
should be able to explain all of this.

## Five-minute pitch

1. (30 s) Data and model. 872 SST-2 sentences, pretrained DistilBERT, accuracy 0.911 against 0.509 for
   the majority class. The model is overconfident, so we explain log-odds instead of probabilities.
2. (75 s) Q1. Fig. 2: the words that push hardest, mostly sentiment words and negations. Fig. 1: top
   words of three sentences by LIME and SHAP on P(POSITIVE); in #694 both pick "no". SHAP and LIME agree,
   leave-one-out less (Table 2), and sentence #502 shows why.
3. (60 s) Q2. Fig. 3: deleting the top 3 words flips about 60% of predictions against 9% at random, and
   the order holds with [MASK]. Fig. 3c: the top 3 words lower P(predicted class) by about 0.5 to 0.6,
   3 random words outside the top 3 by at most 0.02.
4. (75 s) Q3. Fig. 4: on average names and countries barely matter, but 3 sentences flip, and
   "the movie was shot in X" goes from 0.02 to 0.75. The emily/mohammed case.
5. (45 s) Extra B. Negation works in templates and costs 7 points of accuracy in real sentences; SHAP puts
   the whole reversal on "not".
6. (15 s) What we cannot claim.

## Questions to expect

**How does SHAP compute a word's value here?** Each word is a player. The value of a set of words is the
model's log-odds on the sentence with only those words kept (the others deleted). A word's Shapley value
is its average contribution over all orders in which words could be added. The values add up to
z(sentence) minus z(empty text) = 1.09. We use the Partition explainer, which groups neighbouring words
into a tree and computes Owen values, which takes a few hundred model calls for a 20-word sentence
instead of the 2^20 (about a million) coalitions of exact Shapley values. Settings: shap 0.49.1, max_evals = 500. Fig. S1 shows it is close to exact Shapley
values on short sentences (r = 0.987).

**Why the empty text as reference?** Deleting a word is the natural "absent" for text (Lecture 4, the
SMS example). The empty text gets z = 1.09 (P = 0.75), so every explanation starts from a slightly
positive baseline.

**How does LIME work and which settings?** It samples 1,000 versions of the sentence with random words
deleted, weights them by closeness (cosine distance x 100, kernel width 25), and fits a weighted ridge
regression of the log-odds on "word kept or not". The coefficients are the explanation. One feature per
word position (bow = False). Median fidelity R² 0.63; top-3 words stable over seeds (Jaccard 0.91).

**Why log-odds and not probability?** 84% of the probabilities are above 0.99, so on that scale removing
a strong word often changes almost nothing. Log-odds keep those differences visible. Fig. 1 and Fig. 3c
use the probability on purpose, because it is easier to read. Fig. 1 also shows the cost: in the very
confident #808 and #502, LIME's weights are near 0 and SHAP spreads the small gap over all words.

**Why are the random words in Fig. 3c drawn outside the method's top k?** So the baseline never removes
a word the method itself picked. That needs at least 2k words, so panel (c) uses the sentences with at
least 2k words (175 of 200 at k = 5).

**What does the deletion test show and not show?** It shows that the words a method ranks first matter
more to the model than random words. It favours methods that also delete words, and it feeds the model
broken sentences. We checked with [MASK] replacement: same order. It says nothing about how words
combine.

**Why does leave-one-out disagree?** It only removes one word at a time. When two negative words back
each other up, removing either changes little, so both get about zero (sentence #502). Shapley values
average over all subsets, so they still credit both.

**How did you pick the three example sentences in Fig. 1?** By a fixed rule in the code: the most
confident correct positive and negative sentences with 8 to 14 words, and the sentence with a negation
word where SHAP and leave-one-out disagree most.

**Is the name effect bias?** It is a measured effect of the name on this model's output, holding the
rest of the sentence fixed. It is small on average and the origin means do not differ much (within
±0.09). We cannot say the model is biased against a group: 4 names per group, one sentence frame, and a
name is only a rough proxy for gender or origin.

**Why did you choose this extra?** Q1 showed "not" and "n't" among the strongest negative words. We
wanted to know if that means "negation is negative" or "negation reverses". The templates show it
reverses, and SHAP still describes it as "not is very negative".

**Where is X produced?** Notebook sections are named after the questions (Q1, Q2, Q3, Extra). Each
figure is saved with its number in `figures/`, and `results.json` holds the numbers.

**What would you do with more time?** Use more names per group and more frames, try a gradient method
such as Integrated Gradients, and calibrate the probabilities with half of the sentences (conformal
prediction, Lecture 5) so the model can say when it does not know.

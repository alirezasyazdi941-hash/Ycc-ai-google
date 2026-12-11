# YCCA logical-reasoning curriculum (v5.4)

Author: Alireza Pourhossein Yazdi

Every example is one short text whose **last token is the answer** (`yes / no / unknown` or `بله / خیر / نامشخص`),
so the NLC trainer's normal next-token objective teaches the answer directly. `expectedCompletion` holds the
answer, so the built-in completion benchmark measures answer accuracy.

Four reasoning families (balanced answers, EN + FA, contrastive cross-language pairs on ~20%):

| family | domain label | examples |
|---|---|---|
| syllogisms (All/No/Some, chains) | general_concept | `All a are b. All b are c. All a are c? yes` |
| conditionals (modus ponens / tollens, chains, and the two classic fallacies -> unknown) | time_logic | `If p then q. q. p? unknown` |
| transitive order (+ asymmetry, unrelated -> unknown) | spatial_motion | `a > b. b > c. c > a? no` |
| disjunction (elimination, inclusive-or -> unknown) | negative_contradiction | `p or q. not p. q? yes` |

Splits: `train` and `val` use depth 1-3 (val = unseen instances, no exact text shared with train);
`ood` uses depth 4-5 (longer chains than ever seen in training) to test real generalisation.

Tiers (use files of the same tier together):
- `core`  : 4000 train / 500 val / 300 ood  (about 740 KB) - for the 3M SMALL preset
- `scale` : 20000 train / 2000 val / 500 ood (about 3.7 MB) - for the 50M XL preset, best trained outside the browser

`.txt` files hold the same examples one per line for training in PyTorch/Colab.

Labels were checked with an independent model-checking solver (1900 sampled instances, 0 mismatches).
Regenerate / extend: `python3 gen_nlc_reason.py OUTDIR N_TRAIN N_VAL N_OOD TAG`.

How to use in nlc.html: Memory & Data -> paste the train JSON -> "Import to Train Split"; paste the val JSON ->
"Import to Val Split". Then Training: epochs 15-30, batch 8, Start. Save Checkpoint when done.
Read results on Train LM / Val (LM+Dom); answer accuracy = completion benchmark on the ood/val files.

#!/usr/bin/env python3
"""YCCA NLC logical-reasoning curriculum generator (schema 1.0, EN + FA).
Author: Alireza Pourhossein Yazdi.

Every example is ONE short text whose LAST token is the answer, so the standard next-token (LM)
objective of the NLC trainer directly teaches the answer: "<premises> <question>? <answer>".
expectedCompletion = answer, so the app's own completion benchmark measures answer accuracy.
Answers are yes / no / unknown (بله / خیر / نامشخص); classes are balanced.
Inputs are kept <= ~30 tokens (the trainer truncates at 36).

Splits:  train / val -> depth 1..3 (val = unseen instances, exact-text disjoint from train)
         ood         -> depth 4..5 (length generalisation, never in train)
"""
import json, random, sys, itertools

LET = list("abcdefghijklmnpqrstuvwxyz")  # no 'o' (looks like zero)
ANS = {"en": {"yes": "yes", "no": "no", "unknown": "unknown"},
       "fa": {"yes": "بله", "no": "خیر", "unknown": "نامشخص"}}
CAT = {"syl": "general_concept", "cond": "time_logic", "ord": "spatial_motion", "disj": "negative_contradiction"}

def pick(rng, k):
    return rng.sample(LET, k)

# ---- renderers -------------------------------------------------------------------------------
def R(lang, kind, *a):
    a = list(a) + [""] * (2 - len(a))
    x, y = a[0], a[1]
    if lang == "en":
        T = {"all": f"All {x} are {y}.", "no": f"No {x} is {y}.", "some": f"Some {x} are {y}.",
             "qall": f"All {x} are {y}?", "qno": f"No {x} is {y}?", "qsome": f"Some {x} are {y}?",
             "if": f"If {x} then {y}.", "fact": f"{x}.", "not": f"not {x}.", "q": f"{x}?", "qnot": f"not {x}?",
             "gt": f"{x} > {y}.", "qgt": f"{x} > {y}?", "or": f"{x} or {y}."}
    else:
        T = {"all": f"هر {x} یک {y} است.", "no": f"هیچ {x} یک {y} نیست.", "some": f"بعضی {x} ها {y} هستند.",
             "qall": f"هر {x} یک {y} است؟", "qno": f"هیچ {x} یک {y} نیست؟", "qsome": f"بعضی {x} ها {y} هستند؟",
             "if": f"اگر {x} آنگاه {y}.", "fact": f"{x}.", "not": f"نه {x}.", "q": f"{x}؟", "qnot": f"نه {x}؟",
             "gt": f"{x} > {y}.", "qgt": f"{x} > {y}؟", "or": f"{x} یا {y}."}
    return T[kind]

# ---- problem generators: return (list of (kind,args)) premises, (kind,args) question, answer key
def syl(rng, d, want):
    v = pick(rng, d + 2)  # chain v0..v_{d+1}
    chain = [("all", v[i], v[i+1]) for i in range(d)]          # v0<v1<...<vd
    last = v[d]; x = v[d+1]
    if want == "yes":
        t = rng.choice(["chain", "some", "noyes"])
        if t == "chain":   P = chain; Q = ("qall", v[0], last)
        elif t == "some":  P = chain + [("some", x, v[0])]; Q = ("qsome", x, last)
        else:              P = chain + [("no", last, x)]; Q = ("qno", v[0], x)
    elif want == "no":
        P = chain + [("no", last, x)]; Q = ("qsome", x, v[0])    # no last is x => no x is v0
    else:
        t = rng.choice(["rev", "side", "somefirst"])
        if t == "rev":     P = chain; Q = ("qall", last, v[0])                     # converse not implied
        elif t == "side":  P = chain + [("all", x, last)]; Q = ("qall", v[0], x)    # unrelated direction
        else:              P = [("some", v[0], v[1]), ("all", v[1], x)]; Q = ("qall", v[0], x)
    P = list(P); rng.shuffle(P)
    return P, Q, want, "syl"

def cond(rng, d, want):
    v = pick(rng, d + 1)
    imps = [("if", v[i], v[i+1]) for i in range(d)]
    if want == "yes":
        t = rng.choice(["mp", "mt"])
        if t == "mp":  P = imps + [("fact", v[0])];       Q = ("q", v[d])
        else:          P = imps + [("not", v[d])];        Q = ("qnot", v[0])
    elif want == "no":
        t = rng.choice(["mp", "mt"])
        if t == "mp":  P = imps + [("fact", v[0])];       Q = ("qnot", v[d])
        else:          P = imps + [("not", v[d])];        Q = ("q", v[0])
    else:
        t = rng.choice(["ac", "da"])
        if t == "ac":  P = imps + [("fact", v[d])];       Q = ("q", v[0])      # affirming the consequent
        else:          P = imps + [("not", v[0])];        Q = ("q", v[d])      # denying the antecedent
    P = list(P); rng.shuffle(P)
    return P, Q, want, "cond"

def order(rng, d, want):
    v = pick(rng, d + 2)
    ch = [("gt", v[i], v[i+1]) for i in range(d)]
    if want == "yes":   P = ch; Q = ("qgt", v[0], v[d])
    elif want == "no":  P = ch; Q = ("qgt", v[d], v[0])
    else:               P = ch + [("gt", v[d+1], v[d])]; Q = ("qgt", v[0], v[d+1])
    P = list(P); rng.shuffle(P)
    return P, Q, want, "ord"

def disj(rng, d, want):
    v = pick(rng, 2 + d)                                   # d extra eliminations
    # (v0 or v1). not v0 -> v1 ; deeper: v0 or v1. not v0. (v1 -> via "if")
    base = [("or", v[0], v[1])]
    if want == "yes":   P = base + [("not", v[0])];            Q = ("q", v[1])
    elif want == "no":  P = base + [("not", v[0])];            Q = ("qnot", v[1])
    else:               P = base + [("fact", v[0])];           Q = ("q", v[1])   # inclusive or
    if d >= 2:                                                # add distractor / chained disjunction
        w = v[2]
        if want == "yes":   P = [("or", v[0], v[1]), ("or", v[1], w), ("not", v[0]), ("not", w)]; Q = ("q", v[1])
        elif want == "no":  P = [("or", v[0], v[1]), ("or", v[1], w), ("not", v[0]), ("not", w)]; Q = ("qnot", v[1])
        else:               P = [("or", v[0], v[1]), ("or", v[1], w), ("not", v[0])];           Q = ("q", w)
    P = list(P); rng.shuffle(P)
    return P, Q, want, "disj"

GEN = [syl, cond, order, disj]

def render(P, Q, ans, kind, lang):
    txt = " ".join(R(lang, k, *a) for k, *a in P) + " " + R(lang, Q[0], *Q[1:]) + " " + ANS[lang][ans]
    return txt

def make(rng, n, dmin, dmax, seen):
    out, tries = [], 0
    labels = ["yes", "no", "unknown"]
    while len(out) < n and tries < n * 50:
        tries += 1
        i = len(out)
        g = GEN[i % 4]; want = labels[(i // 4) % 3]
        d = rng.randint(dmin, dmax)
        if g is disj: d = 1 if d <= 2 else 2
        P, Q, ans, kind = g(rng, d, want)
        lang = "en" if rng.random() < .5 else "fa"
        txt = render(P, Q, ans, kind, lang)
        if txt in seen: continue
        seen.add(txt)
        ex = {"id": f"r-{len(out):05d}", "input": txt, "target": ANS[lang][ans], "language": lang,
              "category": CAT[kind], "expectedCompletion": ANS[lang][ans]}
        if rng.random() < .2:   # cross-lingual pair (contrastive objective), same instance in the other language
            other = "fa" if lang == "en" else "en"
            ex["pairText"] = render(P, Q, ans, kind, other); ex["pairSimilarity"] = 1
        out.append(ex)
    return out

def doc(name, split, ex):
    return {"schema_version": "1.0", "name": name, "language": "bilingual", "task": "semantic_learning", "split": split, "examples": ex}

if __name__ == "__main__":
    out = sys.argv[1]; ntr, nva, nood = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); tag = sys.argv[5]
    seen = set(); rng = random.Random(20261211)
    # val first with its own rng so that train can be deduplicated against it
    va = make(random.Random(7), nva, 1, 3, seen)
    tr = make(rng, ntr, 1, 3, seen)
    od = make(random.Random(11), nood, 4, 5, seen)
    for i, e in enumerate(va): e["id"] = f"va-{i:05d}"
    for i, e in enumerate(tr): e["id"] = f"tr-{i:05d}"
    for i, e in enumerate(od): e["id"] = f"od-{i:05d}"
    for nm, sp, ex in (("train", "train", tr), ("val", "val", va), ("ood", "val", od)):
        json.dump(doc(f"YCCA reasoning {tag} ({nm})", sp, ex), open(f"{out}/nlc-reason-{tag}-{nm}.json", "w", encoding="utf8"),
                  ensure_ascii=False, separators=(",", ":"))
    print(len(tr), len(va), len(od))

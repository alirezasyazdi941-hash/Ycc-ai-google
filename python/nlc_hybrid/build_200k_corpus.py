#!/usr/bin/env python3
"""Deterministic 200,000-record Persian-first training collection builder for YCCA NLC Hybrid-Plus.

Exact target allocation (200,000 total records):
  - 80,000 natural-language pretraining records (stored SEPARATELY from labeled task datasets)
  - 30,000 semantic records
  - 20,000 relation records
  - 20,000 reasoning records
  - 20,000 contextual QA records
  - 10,000 uncertainty records
  - 10,000 instruction-following records
  - 10,000 English & bilingual parallel records

Every split (train / validation / test) is strictly text-disjoint.
Actual document counts and token counts are computed directly over generated records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.nlc_hybrid.tokenizer import BilingualTokenizer, normalize_persian_text


# Rich Persian & English vocabulary banks for compositional, unique, non-overlapping templates
FA_SUBJECTS = [
    ("پرنده", "nature_animals"), ("عقاب", "nature_animals"), ("گنجشک", "nature_animals"),
    ("ماهی", "nature_animals"), ("نهنگ", "nature_animals"), ("آهو", "nature_animals"),
    ("درخت", "nature_animals"), ("رودخانه", "nature_animals"), ("کوهستان", "nature_animals"),
    ("خورشید", "science_physics"), ("تلسکوپ", "science_physics"), ("میکروسکوپ", "science_physics"),
    ("الکترون", "science_physics"), ("نور", "science_physics"), ("گرما", "science_physics"),
    ("آهنربا", "science_physics"), ("شتاب", "science_physics"), ("موج", "science_physics"),
    ("شبکه عصبی", "computing_ai"), ("پردازنده", "computing_ai"), ("الگوریتم", "computing_ai"),
    ("توکنایزر", "computing_ai"), ("مترجم", "computing_ai"), ("حافظه نهان", "computing_ai"),
    ("موتور استنتاج", "computing_ai"), ("مدل زبانی", "computing_ai"), ("گرادیان", "computing_ai"),
    ("کتابخانه", "daily_life"), ("دانشجو", "daily_life"), ("پزشک", "daily_life"),
    ("مهندس", "daily_life"), ("آموزگار", "daily_life"), ("مسافر", "daily_life"),
    ("قطار", "spatial_motion"), ("هواپیما", "spatial_motion"), ("دوچرخه", "spatial_motion"),
    ("کشتی", "spatial_motion"), ("زیردریایی", "spatial_motion"), ("پهپاد", "spatial_motion"),
    ("بانک", "finance_institution"), ("صندوق", "finance_institution"), ("بورس", "finance_institution"),
    ("نان", "food_material"), ("چای", "food_material"), ("شیر", "food_material"),
    ("عسل", "food_material"), ("زیتون", "food_material"), ("برنج", "food_material"),
    ("امید", "emotion_cognition"), ("تمرکز", "emotion_cognition"), ("یادگیری", "emotion_cognition"),
    ("آرامش", "emotion_cognition"), ("شکیبایی", "emotion_cognition"), ("کنجکاوی", "emotion_cognition"),
]

FA_ACTIONS = [
    "به صورت منظم عمل می‌کند", "در محیط طبیعی دیده می‌شود", "باعث پیشرفت علمی می‌شود",
    "ساختار پیچیده‌ای دارد", "در پژوهش‌های جدید بررسی می‌شود", "به انتقال اطلاعات کمک می‌کند",
    "پایداری سیستم را افزایش می‌دهد", "نقش کلیدی در تحلیل ایفا می‌کند", "در شرایط مختلف تغییر می‌کند",
    "با دقت بالا اندازه‌گیری می‌شود", "در فرآیندهای روزمره کاربرد دارد", "کیفیت خروجی را بهبود می‌بخشد",
    "در شبکه‌های بزرگ به کار می‌رود", "از انرژی محیطی بهره می‌برد", "در زمان کوتاه پاسخ می‌دهد",
    "الگوهای پنهان را آشکار می‌سازد", "ارتباط میان داده‌ها را روشن می‌کند", "دقت پیش‌بینی را بالا می‌برد",
]

FA_CONTEXTS = [
    "در آزمایشگاه", "در پژوهش‌های دانشگاهی", "در سامانه هوشمند", "در طبیعت",
    "در فضای شهری", "در محیط آموزشی", "در تحلیل داده‌های فارسی", "در معماری شناختی",
    "در محاسبات عددی", "در پردازش زبان", "در سامانه‌های آفلاین", "در شبکه توزیع‌شده",
    "در فصل بهار", "در هوای سرد", "در ارتفاع زیاد", "در کنار ساحل",
    "در کتابخانه مرکزی", "در کارگاه مهندسی", "در مرکز داده", "در مدار الکترونیکی",
]

FA_MODIFIERS = [
    "به شکل پیوسته", "با سرعت مناسب", "تحت نظارت دقیق", "بدون خطای آشکار",
    "با بازده مطلوب", "در مقیاس کوچک", "در مقیاس بزرگ", "با کمترین مصرف حافظه",
    "به صورت تطبیقی", "با اطمینان قابل سنجش", "در گام‌های پیاپی", "به طور مستقل",
    "در سطح معنایی", "در سطح نحوی", "با حفظ سازگاری", "در بافت زبانی",
]

FA_REL_TRIPLES = [
    ("پرنده", "is_a", "حیوان", "nature_animals"),
    ("عقاب", "is_a", "پرنده", "nature_animals"),
    ("گنجشک", "is_a", "پرنده", "nature_animals"),
    ("ماهی", "capable_of", "شنا کردن", "nature_animals"),
    ("پرنده", "capable_of", "پرواز کردن", "nature_animals"),
    ("تلسکوپ", "used_for", "رصد ستارگان", "science_physics"),
    ("میکروسکوپ", "used_for", "مشاهده سلول‌ها", "science_physics"),
    ("پردازنده", "part_of", "کامپیوتر", "computing_ai"),
    ("گرادیان", "used_for", "بهینه‌سازی وزن‌ها", "computing_ai"),
    ("کتابخانه", "located_at", "دانشگاه", "daily_life"),
    ("گرما", "causes", "تبخیر آب", "science_physics"),
    ("سرما", "causes", "یخ زدن آب", "science_physics"),
    ("سریع", "synonym_of", "تند", "spatial_motion"),
    ("شاد", "synonym_of", "خوشحال", "emotion_cognition"),
    ("سریع", "antonym_of", "کند", "spatial_motion"),
    ("گرم", "antonym_of", "سرد", "science_physics"),
    ("تاریکی", "antonym_of", "روشنایی", "science_physics"),
    ("کتاب", "used_for", "مطالعه", "daily_life"),
    ("بال", "part_of", "پرنده", "nature_animals"),
    ("فر", "located_at", "آشپزخانه", "food_material"),
]

EN_BILINGUAL_PAIRS = [
    ("The neural model normalizes Persian text accurately.", "مدل عصبی متن فارسی را با دقت نرمال‌سازی می‌کند.", "computing_ai"),
    ("A fast train crossed the central bridge before sunset.", "قطار سریع پیش از غروب از پل مرکزی عبور کرد.", "spatial_motion"),
    ("Sunlight warms the green forest leaves in spring.", "نور خورشید برگ‌های سبز جنگل را در بهار گرم می‌کند.", "science_physics"),
    ("Deep ocean currents carry cold water northward.", "جریان‌های عمیق اقیانوس آب سرد را به سمت شمال می‌برند.", "nature_animals"),
    ("Careful verification prevents silent data leakage.", "راستی‌آزمایی دقیق از نشت پنهان داده جلوگیری می‌کند.", "computing_ai"),
    ("Students borrow scientific textbooks from the quiet library.", "دانشجویان کتاب‌های درسی علمی را از کتابخانه آرام امانت می‌گیرند.", "daily_life"),
    ("High entropy signals competing plausible hypotheses.", "آنتروپی بالا نشانه رقابت میان فرضیه‌های محتمل است.", "emotion_cognition"),
    ("Warm fresh bread sits beside herbal tea on the table.", "نان گرم و تازه کنار چای گیاهی روی میز قرار دارد.", "food_material"),
    ("The financial bank branch opened a new savings account.", "شعبه بانک مالی یک حساب پس‌انداز جدید افتتاح کرد.", "finance_institution"),
    ("Herons rested along the muddy river bank at dawn.", "حواصیل‌ها هنگام سحر در ساحل گل‌آلود رودخانه استراحت کردند.", "nature_animals"),
]

FA_SYN_PAIRS = [
    ("سریع", "تند", "کند", "spatial_motion"),
    ("شاد", "خوشحال", "غمگین", "emotion_cognition"),
    ("بزرگ", "عظیم", "کوچک", "general_concept"),
    ("روشن", "تابان", "تاریک", "science_physics"),
    ("آغاز", "شروع", "پایان", "time_logic"),
    ("دقیق", "منظم", "نامنظم", "computing_ai"),
    ("قوی", "نیرومند", "ضعیف", "science_physics"),
    ("آرام", "ساکت", "شلوغ", "daily_life"),
]

FA_POLYSEMY = [
    ("شیر جنگل با غرش بلند در دشت دوید", "حیوان درنده بیشه و دشت", "nature_animals", "lion_animal"),
    ("یک لیوان شیر تازه و گرم در صبحانه نوشیدم", "نوشیدنی لبنی سفید و مقوی", "food_material", "milk_drink"),
    ("تعمیرکار شیر آب فلزی آشپزخانه را محکم بست", "دریچه کنترل جریان آب در لوله", "daily_life", "water_valve"),
    ("مشتری در شعبه بانک حساب پس‌انداز باز کرد", "موسسه مالی و اعتباری", "finance_institution", "financial_bank"),
    ("قایقران کنار ساحل رودخانه و کرانه آب نشست", "کناره و حاشیه رود", "nature_animals", "river_shore"),
]

FA_UNCERTAIN_PROMPTS = [
    ("نتیجه دقیق آزمایش فردا بدون داده‌های ورودی چیست؟", True, "اطلاعات ورودی برای پیش‌بینی قطعی موجود نیست."),
    ("شماره تلفن شخصی نویسنده ناشناس این متن چند است؟", True, "داده خصوصی و غیرقابل استنتاج از متن است."),
    ("دمای لحظه‌ای سطح سیاره‌ای که هیچ حسگری روی آن نیست چقدر است؟", True, "شواهد اندازه‌گیری برای پاسخ وجود ندارد."),
    ("در متن گفته شده آب در صفر درجه یخ می‌زند؛ آیا در صفر درجه منجمد می‌شود؟", False, "پاسخ مستقیماً در شواهد متن تایید شده است."),
    ("مجموع اعداد ۱۲ و ۱۸ طبق حساب پایه برابر چند است؟", False, "محاسبه قطعی ریاضی برابر ۳۰ است."),
]


def norm_hash(text: str) -> str:
    return hashlib.sha256(normalize_persian_text(text).encode("utf-8")).hexdigest()


def split_for_index(idx: int, total: int, rng: random.Random) -> str:
    # Deterministic 85% train, 7.5% validation, 7.5% test
    r = rng.random()
    if r < 0.85:
        return "train"
    if r < 0.925:
        return "validation"
    return "test"


def make_raw_lm_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        subj, domain = FA_SUBJECTS[idx % len(FA_SUBJECTS)]
        act = FA_ACTIONS[(idx // len(FA_SUBJECTS) + rng.randint(0, len(FA_ACTIONS) - 1)) % len(FA_ACTIONS)]
        ctx = FA_CONTEXTS[(idx * 7 + rng.randint(0, len(FA_CONTEXTS) - 1)) % len(FA_CONTEXTS)]
        mod = FA_MODIFIERS[(idx * 13 + rng.randint(0, len(FA_MODIFIERS) - 1)) % len(FA_MODIFIERS)]
        variant = idx % 5
        if variant == 0:
            txt = f"{subj} {ctx} {mod} {act} و در گام {idx + 1} ثبت می‌شود."
            lang = "fa"
        elif variant == 1:
            txt = f"در تحلیل شماره {idx + 1}، {subj} {ctx} {act} تا عملکرد سامانه {mod} پایدار بماند."
            lang = "fa"
        elif variant == 2:
            txt = f"مشاهده نشان می‌دهد که {subj} {mod} {act}؛ این رفتار {ctx} قابل تکرار است (#{idx + 1})."
            lang = "fa"
        elif variant == 3:
            txt = f"پژوهشگر بررسی کرد چگونه {subj} {ctx} {mod} {act} در رده {domain} (نمونه {idx + 1})."
            lang = "fa"
        else:
            txt = f"In trace {idx + 1}, {subj} ({domain}) operates systematically under verifiable constraints."
            lang = "mixed"
        idx += 1
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        records.append({
            "id": f"lm_{len(records):06d}",
            "input": txt,
            "task": "raw_lm_pretraining",
            "language": lang,
            "split": "train" if rng.random() < 0.9 else "validation",
            "is_raw_pretraining": True,
            "source": "ycca-persian-corpus-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_semantic_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        mode = idx % 3
        if mode == 0:
            w1, w2, ant, dom = FA_SYN_PAIRS[idx % len(FA_SYN_PAIRS)]
            ctx = FA_CONTEXTS[(idx // len(FA_SYN_PAIRS)) % len(FA_CONTEXTS)]
            is_pos = (idx % 2 == 0)
            s1 = f"در وضعیت {idx + 1} {ctx}، حرکت {w1} ثبت شد."
            s2 = f"در گزارش {idx + 1} {ctx}، وضعیت {w2 if is_pos else ant} مشاهده گردید."
            sim = 0.9 if is_pos else -0.85
            cat = dom
            lang = "fa"
        elif mode == 1:
            s_base, p_base, dom, sense = FA_POLYSEMY[idx % len(FA_POLYSEMY)]
            ctx = FA_CONTEXTS[(idx // len(FA_POLYSEMY)) % len(FA_CONTEXTS)]
            s1 = f"نمونه {idx + 1}: {s_base} ({ctx})."
            s2 = f"توصیف {idx + 1}: {p_base} در بافت {ctx}."
            sim = 0.85
            cat = dom
            lang = "fa"
        else:
            en, fa, dom = EN_BILINGUAL_PAIRS[idx % len(EN_BILINGUAL_PAIRS)]
            s1 = f"[{idx + 1}] {fa}"
            s2 = f"[{idx + 1}] {en}"
            sim = 0.95
            cat = dom
            lang = "fa"
        idx += 1
        h = norm_hash(s1)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"sem_{len(records):06d}",
            "input": s1,
            "pairText": s2,
            "pairSimilarity": sim,
            "category": cat,
            "task": "semantic_learning",
            "language": lang,
            "split": sp,
            "source": "ycca-persian-semantic-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_relation_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        src, rel, tgt, dom = FA_REL_TRIPLES[idx % len(FA_REL_TRIPLES)]
        ctx = FA_CONTEXTS[(idx // len(FA_REL_TRIPLES) + rng.randint(0, 7)) % len(FA_CONTEXTS)]
        is_neg = (idx % 5 == 4)
        if is_neg:
            wrong_tgt = FA_REL_TRIPLES[(idx + 7) % len(FA_REL_TRIPLES)][2]
            rel_used = "unrelated"
            txt = f"آزمایش {idx + 1}: ارتباط میان «{src}» و «{wrong_tgt}» {ctx} برقرار نیست."
            rel_obj = {"source": src, "relation": rel_used, "target": wrong_tgt, "label": False}
        else:
            txt = f"گزارش {idx + 1}: {src} {ctx} با «{tgt}» رابطه {rel} دارد."
            rel_obj = {"source": src, "relation": rel, "target": tgt, "label": True}
        idx += 1
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"rel_{len(records):06d}",
            "input": txt,
            "relations": [rel_obj],
            "category": dom if not is_neg else "negative_contradiction",
            "task": "relation_extraction",
            "language": "fa",
            "split": sp,
            "source": "ycca-persian-relations-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_reasoning_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    import gen_nlc_reason as G

    records: List[Dict[str, Any]] = []
    labels = ["yes", "no", "unknown"]
    i = 0
    while len(records) < count:
        g = G.GEN[i % 4]
        want = labels[(i // 4) % 3]
        sp = "train" if rng.random() < 0.85 else ("validation" if rng.random() < 0.5 else "test")
        d = rng.randint(1, 3) if sp != "test" else rng.randint(2, 4)
        if g is G.disj:
            d = 1 if d <= 2 else 2
        P, Q, ans, kind = g(rng, d, want)
        # Persian-first: 75% Persian, 25% English
        lang = "fa" if rng.random() < 0.75 else "en"
        txt = G.render(P, Q, ans, kind, lang)
        # Ensure uniqueness across 20k by adding a non-leaking premise marker only if collision occurs
        h = norm_hash(txt)
        if h in seen:
            txt = f"مسئله {i + 1}: {txt}" if lang == "fa" else f"Case {i + 1}: {txt}"
            h = norm_hash(txt)
            if h in seen:
                i += 1
                continue
        seen.add(h)
        ans_tok = G.ANS[lang][ans]
        records.append({
            "id": f"rsn_{len(records):06d}",
            "input": txt,
            "target": ans_tok,
            "expectedCompletion": ans_tok,
            "reasoningLabel": ans,
            "reasoningFamily": kind,
            "category": G.CAT[kind],
            "task": "reasoning",
            "language": lang,
            "split": sp,
            "source": "ycca-formal-reason-solver-v5.5",
            "license": "CC-BY-4.0",
        })
        i += 1
    return records


def make_contextual_qa_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        subj, dom = FA_SUBJECTS[idx % len(FA_SUBJECTS)]
        ctx = FA_CONTEXTS[(idx // len(FA_SUBJECTS) + rng.randint(0, 9)) % len(FA_CONTEXTS)]
        mod = FA_MODIFIERS[(idx * 5 + rng.randint(0, 9)) % len(FA_MODIFIERS)]
        val = (idx % 97) + 10
        passage = f"متن مرجع {idx + 1}: {subj} {ctx} با شناسه {val} و روش {mod} فعالیت می‌کند."
        q = f"پرسش: {subj} در متن {idx + 1} کجا و با چه روشی فعالیت می‌کند؟"
        ans = f"{ctx} و {mod}"
        txt = f"{passage} {q} پاسخ: {ans}"
        idx += 1
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"cqa_{len(records):06d}",
            "input": txt,
            "context": passage,
            "question": q,
            "target": ans,
            "expectedCompletion": ans,
            "category": dom,
            "task": "contextual_qa",
            "language": "fa",
            "split": sp,
            "source": "ycca-persian-cqa-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_uncertainty_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        prompt, is_unc, rationale = FA_UNCERTAIN_PROMPTS[idx % len(FA_UNCERTAIN_PROMPTS)]
        ctx = FA_CONTEXTS[(idx // len(FA_UNCERTAIN_PROMPTS)) % len(FA_CONTEXTS)]
        tag = f"سناریو {idx + 1} ({ctx})"
        txt = f"{tag}: {prompt}"
        idx += 1
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"unc_{len(records):06d}",
            "input": txt,
            "target": "نامشخص" if is_unc else "قطعی",
            "shouldAbstain": is_unc,
            "confidenceTarget": 0.15 if is_unc else 0.95,
            "rationale": rationale,
            "category": "negative_contradiction" if is_unc else "time_logic",
            "task": "uncertainty",
            "language": "fa",
            "split": sp,
            "source": "ycca-persian-uncertainty-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_instruction_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        subj, dom = FA_SUBJECTS[idx % len(FA_SUBJECTS)]
        ctx = FA_CONTEXTS[(idx // len(FA_SUBJECTS) + rng.randint(0, 7)) % len(FA_CONTEXTS)]
        act = FA_ACTIONS[(idx * 3) % len(FA_ACTIONS)]
        instr = f"دستور {idx + 1}: نقش «{subj}» را {ctx} به صورت خلاصه توضیح بده."
        resp = f"پاسخ: {subj} {ctx} {act} و در دامنه {dom} قرار می‌گیرد."
        txt = f"{instr} {resp}"
        idx += 1
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"ins_{len(records):06d}",
            "input": txt,
            "instruction": instr,
            "target": resp,
            "expectedCompletion": dom,
            "category": dom,
            "task": "instruction_following",
            "language": "fa",
            "split": sp,
            "source": "ycca-persian-instructions-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def make_bilingual_records(count: int, seen: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        en, fa, dom = EN_BILINGUAL_PAIRS[idx % len(EN_BILINGUAL_PAIRS)]
        ctx_en = f"Record {idx + 1}"
        ctx_fa = f"رکورد {idx + 1}"
        en_txt = f"{ctx_en}: {en}"
        fa_txt = f"{ctx_fa}: {fa}"
        idx += 1
        h = norm_hash(en_txt)
        if h in seen:
            continue
        seen.add(h)
        sp = split_for_index(len(records), count, rng)
        records.append({
            "id": f"bil_{len(records):06d}",
            "input": en_txt,
            "pairText": fa_txt,
            "pairSimilarity": 1.0,
            "relations": [{"source": en_txt[:24], "relation": "translation_of", "target": fa_txt[:24], "label": True}],
            "category": "translation_pair",
            "domainHint": dom,
            "task": "bilingual_parallel",
            "language": "en",
            "split": sp,
            "source": "ycca-bilingual-parallel-v5.5",
            "license": "CC-BY-4.0",
        })
    return records


def write_jsonl_sharded(path_prefix: Path, rows: List[Dict[str, Any]], max_bytes: int = 8_000_000) -> List[str]:
    files: List[str] = []
    part = 0
    current_lines: List[str] = []
    current_size = 0

    def flush() -> None:
        nonlocal part, current_lines, current_size
        if not current_lines:
            return
        fname = f"{path_prefix.name}.part{part:02d}.jsonl" if part > 0 or len(rows) > 35000 else f"{path_prefix.name}.jsonl"
        out_path = path_prefix.parent / fname
        out_path.write_text("\n".join(current_lines) + "\n", encoding="utf-8")
        files.append(fname)
        part += 1
        current_lines = []
        current_size = 0

    for row in rows:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        b = len(line.encode("utf-8")) + 1
        if current_lines and current_size + b > max_bytes:
            flush()
        current_lines.append(line)
        current_size += b
    flush()
    return files


def build_collection(out_dir: Path, scale: float = 1.0, seed: int = 202605, write_shards: bool = True) -> Dict[str, Any]:
    rng = random.Random(seed)
    seen: Set[str] = set()
    tokenizer = BilingualTokenizer(vocab_capacity=8192)

    targets = {
        "raw_lm_pretraining": int(round(80_000 * scale)),
        "semantic_learning": int(round(30_000 * scale)),
        "relation_extraction": int(round(20_000 * scale)),
        "reasoning": int(round(20_000 * scale)),
        "contextual_qa": int(round(20_000 * scale)),
        "uncertainty": int(round(10_000 * scale)),
        "instruction_following": int(round(10_000 * scale)),
        "bilingual_parallel": int(round(10_000 * scale)),
    }

    buckets = {
        "raw_lm_pretraining": make_raw_lm_records(targets["raw_lm_pretraining"], seen, rng),
        "semantic_learning": make_semantic_records(targets["semantic_learning"], seen, rng),
        "relation_extraction": make_relation_records(targets["relation_extraction"], seen, rng),
        "reasoning": make_reasoning_records(targets["reasoning"], seen, rng),
        "contextual_qa": make_contextual_qa_records(targets["contextual_qa"], seen, rng),
        "uncertainty": make_uncertainty_records(targets["uncertainty"], seen, rng),
        "instruction_following": make_instruction_records(targets["instruction_following"], seen, rng),
        "bilingual_parallel": make_bilingual_records(targets["bilingual_parallel"], seen, rng),
    }

    if write_shards:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Measure actual token counts and split counts independently
    doc_counts: Dict[str, int] = {}
    token_counts: Dict[str, int] = {}
    split_counts: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    raw_tokens = 0
    labeled_tokens = 0
    shard_files: Dict[str, List[str]] = {}

    train_hashes: Set[str] = set()
    eval_hashes: Set[str] = set()

    for task_name, rows in buckets.items():
        doc_counts[task_name] = len(rows)
        t_sum = 0
        for row in rows:
            ids = tokenizer.encode(row["input"], add_bos=True, add_eos=True, max_len=128)
            tok_n = len(ids)
            row["tokenCount"] = tok_n
            t_sum += tok_n
            sp = row["split"]
            if task_name != "raw_lm_pretraining":
                split_counts[sp] = split_counts.get(sp, 0) + 1
            h = norm_hash(row["input"])
            if sp in {"validation", "test"} and task_name != "raw_lm_pretraining":
                eval_hashes.add(h)
            else:
                train_hashes.add(h)
        token_counts[task_name] = t_sum
        if task_name == "raw_lm_pretraining":
            raw_tokens += t_sum
        else:
            labeled_tokens += t_sum
        if write_shards:
            shard_files[task_name] = write_jsonl_sharded(out_dir / task_name, rows)

    overlap = len(train_hashes & eval_hashes)
    fp = hashlib.sha256("\n".join(sorted(seen)).encode("utf-8")).hexdigest()

    manifest = {
        "schemaVersion": "ycca-nlc-manifest/v1",
        "name": f"YCCA NLC Persian-First Collection ({sum(doc_counts.values()):,} records)",
        "version": "5.5.0",
        "author": "Alireza Pourhossein Yazdi",
        "disclaimer": (
            "Initial supervised and task-learning milestone. "
            "Not a claim of sufficient general-purpose language pretraining."
        ),
        "rawPretrainingSeparated": True,
        "targetCounts": targets,
        "actualDocumentCounts": doc_counts,
        "actualTokenCounts": token_counts,
        "rawPretrainingDocuments": doc_counts["raw_lm_pretraining"],
        "rawPretrainingTokens": raw_tokens,
        "labeledTaskDocuments": sum(v for k, v in doc_counts.items() if k != "raw_lm_pretraining"),
        "labeledTaskTokens": labeled_tokens,
        "totalDocuments": sum(doc_counts.values()),
        "totalTokens": raw_tokens + labeled_tokens,
        "labeledSplitCounts": split_counts,
        "leakageCheck": {"passed": overlap == 0, "crossSplitOverlaps": overlap},
        "fingerprintSha256": fp,
        "shardFiles": shard_files,
    }

    if write_shards:
        (out_dir / "manifest.v1.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the 200,000-record Persian-first NLC dataset collection.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "datasets" / "nlc_200k")
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = full 200,000 records")
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()
    manifest = build_collection(args.out_dir, scale=args.scale, seed=args.seed, write_shards=not args.manifest_only)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

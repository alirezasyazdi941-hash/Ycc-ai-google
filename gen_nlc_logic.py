#!/usr/bin/env python3
"""Bilingual logic dataset generator for YCCA NLC (schema 1.0).
Author: Alireza Pourhossein Yazdi. Split is done BY FACT, so no fact appears in both train and val.
"""
import json, re, sys

MASS = {"soap","bread","money","medicine"}
BAD = {("part_of","root","tree"),("capable_of","monkey","jump"),("capable_of","bird","see far away"),
       ("capable_of","kangaroo","climb trees"),("capable_of","camel","swim"),("capable_of","cow","gallop"),
       ("causes","heating","plant growth"),("causes","wind","poor visibility"),("located_at","student","a library"),
       ("located_at","book","a classroom"),("located_at","bird","a kitchen"),("located_at","farmer","a bedroom"),
       ("causes","fog","shivering"),("causes","friction","cooling"),("located_at","chef","a nest"),
       ("capable_of","bird","jump"),("capable_of","fish","jump")}

def art(n):
    if n in MASS:
        return n
    if n.startswith(("a ", "an ", "the ")) or n[0].isupper():
        return n
    return ("an " if n[0] in "aeiou" else "a ") + n

def cap(s):
    return s[0].upper() + s[1:]

# (category, a_en, b_en, a_fa, b_fa, extra)
F = {}
F["is_a"] = [  # extra = domain group for safe negatives
 ("nature_animals","cat","animal","گربه","حیوان","A"),("nature_animals","sparrow","bird","گنجشک","پرنده","A"),
 ("nature_animals","eagle","bird","عقاب","پرنده","A"),("nature_animals","shark","fish","کوسه","ماهی","A"),
 ("nature_animals","ant","insect","مورچه","حشره","A"),("nature_animals","bee","insect","زنبور","حشره","A"),
 ("nature_animals","whale","mammal","نهنگ","پستاندار","A"),("nature_animals","horse","mammal","اسب","پستاندار","A"),
 ("nature_animals","frog","amphibian","قورباغه","دوزیست","A"),("nature_animals","snake","reptile","مار","خزنده","A"),
 ("food_material","apple","fruit","سیب","میوه","P"),("food_material","banana","fruit","موز","میوه","P"),
 ("food_material","lemon","fruit","لیمو","میوه","P"),("food_material","carrot","vegetable","هویج","سبزی","P"),
 ("food_material","potato","vegetable","سیب‌زمینی","سبزی","P"),("nature_animals","rose","flower","گل رز","گل","P"),
 ("nature_animals","tulip","flower","لاله","گل","P"),("nature_animals","oak","tree","بلوط","درخت","P"),
 ("daily_life","car","vehicle","ماشین","وسیله نقلیه","T"),("daily_life","bus","vehicle","اتوبوس","وسیله نقلیه","T"),
 ("daily_life","truck","vehicle","کامیون","وسیله نقلیه","T"),("computing_ai","laptop","computer","لپ‌تاپ","رایانه","T"),
 ("daily_life","hammer","tool","چکش","ابزار","T"),("daily_life","violin","instrument","ویولن","ساز","T"),
 ("daily_life","piano","instrument","پیانو","ساز","T"),
]
F["part_of"] = [
 ("daily_life","wheel","car","چرخ","ماشین",""),("nature_animals","petal","flower","گلبرگ","گل",""),
 ("nature_animals","leaf","tree","برگ","درخت",""),("daily_life","page","book","صفحه","کتاب",""),
 ("computing_ai","keyboard","laptop","صفحه‌کلید","لپ‌تاپ",""),("nature_animals","wing","bird","بال","پرنده",""),
 ("daily_life","engine","car","موتور","ماشین",""),("nature_animals","branch","tree","شاخه","درخت",""),
 ("daily_life","roof","house","سقف","خانه",""),("computing_ai","screen","phone","صفحه‌نمایش","تلفن همراه",""),
 ("nature_animals","tail","fish","دم","ماهی",""),("daily_life","door","house","در","خانه",""),
 ("daily_life","chapter","book","فصل","کتاب",""),("daily_life","lens","camera","عدسی","دوربین",""),
 ("daily_life","pedal","bicycle","پدال","دوچرخه",""),("daily_life","string","guitar","سیم","گیتار",""),
 ("nature_animals","beak","bird","منقار","پرنده",""),("nature_animals","root","plant","ریشه","گیاه",""),
]
F["used_for"] = [
 ("daily_life","knife","cutting","چاقو","بریدن",""),("daily_life","spoon","eating soup","قاشق","خوردن سوپ",""),
 ("daily_life","umbrella","staying dry","چتر","خشک ماندن",""),("daily_life","key","opening doors","کلید","باز کردن در",""),
 ("daily_life","broom","sweeping","جارو","جارو کردن",""),("science_physics","telescope","observing stars","تلسکوپ","رصد ستارگان",""),
 ("science_physics","thermometer","measuring temperature","دماسنج","اندازه‌گیری دما",""),
 ("daily_life","camera","taking photos","دوربین","عکس گرفتن",""),("daily_life","oven","baking bread","فر","پختن نان",""),
 ("daily_life","shovel","digging","بیل","کندن زمین",""),("daily_life","soap","washing","صابون","شستن",""),
 ("computing_ai","microphone","recording sound","میکروفون","ضبط صدا",""),("science_physics","ruler","measuring length","خط‌کش","اندازه‌گیری طول",""),
 ("computing_ai","calculator","doing arithmetic","ماشین‌حساب","محاسبه",""),("spatial_motion","map","finding directions","نقشه","مسیریابی",""),
 ("daily_life","lamp","lighting a room","چراغ","روشن کردن اتاق",""),("daily_life","needle","sewing","سوزن","دوختن",""),
 ("food_material","refrigerator","keeping food cold","یخچال","سرد نگه داشتن غذا",""),("daily_life","blanket","staying warm","پتو","گرم ماندن",""),
 ("daily_life","towel","drying","حوله","خشک کردن",""),
]
F["located_at"] = [
 ("nature_animals","fish","the sea","ماهی","دریا",""),("nature_animals","camel","a desert","شتر","بیابان",""),
 ("daily_life","book","a library","کتاب","کتابخانه",""),("daily_life","patient","a hospital","بیمار","بیمارستان",""),
 ("daily_life","chef","a kitchen","سرآشپز","آشپزخانه",""),("daily_life","bed","a bedroom","تخت","اتاق خواب",""),
 ("nature_animals","penguin","Antarctica","پنگوئن","قطب جنوب",""),("food_material","bread","a bakery","نان","نانوایی",""),
 ("daily_life","medicine","a pharmacy","دارو","داروخانه",""),("spatial_motion","plane","an airport","هواپیما","فرودگاه",""),
 ("spatial_motion","train","a station","قطار","ایستگاه",""),("finance_institution","money","a bank","پول","بانک",""),
 ("daily_life","student","a classroom","دانش‌آموز","کلاس",""),("science_physics","star","the sky","ستاره","آسمان",""),
 ("nature_animals","bird","a nest","پرنده","لانه",""),("daily_life","farmer","a farm","کشاورز","مزرعه",""),
 ("finance_institution","judge","a court","قاضی","دادگاه",""),("nature_animals","polar bear","the Arctic","خرس قطبی","قطب شمال",""),
 ("daily_life","swimmer","a pool","شناگر","استخر",""),("spatial_motion","sailor","a ship","ملوان","کشتی",""),
]
F["causes"] = [
 ("science_physics","rain","floods","باران","سیل",""),("science_physics","heat","sweating","گرما","عرق کردن",""),
 ("daily_life","exercise","fatigue","ورزش","خستگی",""),("daily_life","lack of sleep","tiredness","کم‌خوابی","خستگی",""),
 ("science_physics","sunlight","plant growth","نور خورشید","رشد گیاه",""),("science_physics","friction","heat","اصطکاک","گرما",""),
 ("science_physics","cold","shivering","سرما","لرزیدن",""),("science_physics","wind","waves","باد","موج",""),
 ("nature_animals","drought","famine","خشکسالی","قحطی",""),("science_physics","air pollution","illness","آلودگی هوا","بیماری",""),
 ("nature_animals","deforestation","soil erosion","جنگل‌زدایی","فرسایش خاک",""),("science_physics","vaccination","immunity","واکسیناسیون","ایمنی",""),
 ("science_physics","gravity","falling","گرانش","سقوط",""),("science_physics","lightning","thunder","برق آسمان","رعد",""),
 ("science_physics","heating","expansion","گرمایش","انبساط",""),("science_physics","evaporation","cooling","تبخیر","خنکی",""),
 ("emotion_cognition","anger","mistakes","عصبانیت","اشتباه",""),("science_physics","fog","poor visibility","مه","کاهش دید",""),
 ("daily_life","smoke","coughing","دود","سرفه",""),("daily_life","laziness","delay","تنبلی","تأخیر",""),
 ("daily_life","noise","distraction","سروصدا","حواس‌پرتی",""),
]
F["antonym_of"] = [
 ("general_concept","hot","cold","داغ","سرد",""),("general_concept","big","small","بزرگ","کوچک",""),
 ("general_concept","fast","slow","سریع","آهسته",""),("spatial_motion","up","down","بالا","پایین",""),
 ("time_logic","day","night","روز","شب",""),("emotion_cognition","happy","sad","شاد","غمگین",""),
 ("general_concept","open","closed","باز","بسته",""),("general_concept","full","empty","پر","خالی",""),
 ("general_concept","light","dark","روشن","تاریک",""),("general_concept","strong","weak","قوی","ضعیف",""),
 ("time_logic","early","late","زود","دیر",""),("finance_institution","rich","poor","ثروتمند","فقیر",""),
 ("general_concept","wet","dry","خیس","خشک",""),("general_concept","hard","soft","سخت","نرم",""),
 ("emotion_cognition","love","hate","عشق","نفرت",""),("daily_life","win","lose","بردن","باختن",""),
 ("finance_institution","buy","sell","خریدن","فروختن",""),("time_logic","begin","end","شروع","پایان",""),
 ("general_concept","clean","dirty","تمیز","کثیف",""),("spatial_motion","near","far","نزدیک","دور",""),
]
F["synonym_of"] = [
 ("general_concept","quick","fast","تند","سریع",""),("time_logic","begin","start","آغاز","شروع",""),
 ("emotion_cognition","happy","glad","شاد","خوشحال",""),("daily_life","car","automobile","ماشین","خودرو",""),
 ("daily_life","house","home","خانه","منزل",""),("daily_life","doctor","physician","دکتر","پزشک",""),
 ("daily_life","kid","child","بچه","کودک",""),("general_concept","ill","sick","مریض","بیمار",""),
 ("general_concept","error","mistake","خطا","اشتباه",""),("general_concept","answer","reply","جواب","پاسخ",""),
 ("emotion_cognition","angry","mad","عصبانی","خشمگین",""),("general_concept","difficult","hard","دشوار","سخت",""),
]
# capable_of: (cat, a_en, verb_en, a_fa, verb_fa, tfa_noun)
F["capable_of"] = [
 ("nature_animals","bird","fly","پرنده","پرواز کند","پرواز"),("nature_animals","fish","swim","ماهی","شنا کند","شنا"),
 ("nature_animals","dog","bark","سگ","پارس کند","پارس"),("nature_animals","cheetah","run very fast","یوزپلنگ","خیلی سریع بدود","دویدن"),
 ("nature_animals","monkey","climb trees","میمون","از درخت بالا برود","بالا رفتن"),("nature_animals","bee","make honey","زنبور","عسل تولید کند","تولید عسل"),
 ("nature_animals","spider","spin webs","عنکبوت","تار ببافد","تار تنیدن"),("nature_animals","cow","give milk","گاو","شیر بدهد","شیر دادن"),
 ("nature_animals","eagle","see far away","عقاب","دور را ببیند","دیدن از دور"),("nature_animals","frog","jump","قورباغه","بپرد","پریدن"),
 ("nature_animals","camel","survive in deserts","شتر","در بیابان زنده بماند","زنده ماندن در بیابان"),
 ("computing_ai","computer","store data","رایانه","داده ذخیره کند","ذخیره داده"),("daily_life","baby","cry","نوزاد","گریه کند","گریه"),
 ("daily_life","singer","sing","خواننده","آواز بخواند","آواز خواندن"),("nature_animals","kangaroo","hop","کانگورو","جست بزند","جست‌وخیز"),
 ("nature_animals","hen","lay eggs","مرغ","تخم بگذارد","تخم‌گذاری"),("nature_animals","horse","gallop","اسب","چهارنعل برود","چهارنعل"),
]
# translation_of: (en, translit, fa)
TR = [("sun","khorshid","خورشید"),("moon","mah","ماه"),("tree","derakht","درخت"),("house","khaneh","خانه"),
      ("bread","nan","نان"),("cat","gorbeh","گربه"),("friend","dust","دوست"),("school","madreseh","مدرسه"),
      ("city","shahr","شهر"),("mountain","kuh","کوه"),("sea","darya","دریا"),("fire","atash","آتش"),
      ("flower","gol","گل"),("night","shab","شب"),("morning","sobh","صبح"),("door","dar","در"),
      ("window","panjereh","پنجره"),("table","miz","میز"),("chair","sandali","صندلی"),("heart","ghalb","قلب"),
      ("rain","baran","باران"),("snow","barf","برف"),("wind","bad","باد"),("river","rud","رود"),("bird","parandeh","پرنده")]

def sent(rel, f):
    """-> dict(en_in,en_tg,fa_in,fa_tg, concepts_en, concepts_fa)"""
    c, a, b, A, B, x = f
    if rel == "is_a":
        return dict(en_in=f"{cap(art(a))} is {art(b)}.", en_tg=f"Every {a} is a kind of {b}.",
                    fa_in=f"{A} یک {B} است.", fa_tg=f"هر {A} نوعی {B} است.", ce=(a,b), cf=(A,B))
    if rel == "part_of":
        return dict(en_in=f"{cap(art(a))} is part of {art(b)}.", en_tg=f"{cap(art(b))} has {art(a)}.",
                    fa_in=f"{A} جزئی از {B} است.", fa_tg=f"{B} یک {A} دارد.", ce=(a,b), cf=(A,B))
    if rel == "used_for":
        return dict(en_in=f"{cap(art(a))} is used for {b}.", en_tg=f"People use {art(a)} for {b}.",
                    fa_in=f"{A} برای {B} استفاده می‌شود.", fa_tg=f"از {A} برای {B} استفاده می‌کنیم.", ce=(a,b), cf=(A,B))
    if rel == "located_at":
        return dict(en_in=f"{cap(art(a))} is found in {b if b[0].isupper() else art(b)}.", en_tg=f"You can find {art(a)} in {b if b[0].isupper() else art(b)}.",
                    fa_in=f"{A} در {B} پیدا می‌شود.", fa_tg=f"{A} را می‌توان در {B} پیدا کرد.", ce=(a,b.replace('the ','').replace('a ','',1) if b.startswith(('a ','the ','an ')) else b), cf=(A,B))
    if rel == "causes":
        return dict(en_in=f"{cap(a)} causes {b}.", en_tg=f"{cap(b)} results from {a}.",
                    fa_in=f"{A} باعث {B} می‌شود.", fa_tg=f"{B} از {A} به وجود می‌آید.", ce=(a,b), cf=(A,B))
    if rel == "antonym_of":
        return dict(en_in=f"{cap(a)} is the opposite of {b}.", en_tg=f"{cap(a)} and {b} have opposite meanings.",
                    fa_in=f"{A} متضاد {B} است.", fa_tg=f"{A} و {B} معنای مخالف دارند.", ce=(a,b), cf=(A,B))
    if rel == "synonym_of":
        return dict(en_in=f"{cap(a)} means the same as {b}.", en_tg=f"{cap(a)} and {b} are synonyms.",
                    fa_in=f"{A} هم‌معنی {B} است.", fa_tg=f"{A} و {B} مترادف‌اند.", ce=(a,b), cf=(A,B))
    if rel == "capable_of":
        return dict(en_in=f"{cap(art(a))} can {b}.", en_tg=f"{cap(art(a))} is able to {b}.",
                    fa_in=f"{A} می‌تواند {B}.", fa_tg=f"{A} توانایی {x} دارد.", ce=(a,b.split()[0]), cf=(A,x))
    raise ValueError(rel)

def rec(idp, lang, split_i, inp, tg, cat, concepts, rel, s, t, label, pair, sim):
    e = {"id": idp, "input": inp, "target": tg, "language": lang, "category": cat, "concepts": list(concepts),
         "relations": [{"source": s, "relation": rel, "target": t, "label": label}]}
    if pair: e["pairText"] = pair; e["pairSimilarity"] = sim
    return e

def build():
    train, val = [], []
    n = {"train": 0, "val": 0}
    def add(split, ex_en, ex_fa):
        (train if split == "train" else val).extend([ex_en, ex_fa])
    for rel, facts in F.items():
        for i, f in enumerate(facts):
            split = "val" if i % 5 == 4 else "train"
            s = sent(rel, f); n[split] += 1; k = f"{split[:2]}-{rel}-{i:02d}"
            ce, cf = s["ce"], s["cf"]
            add(split,
                rec(k+"-en","en",i,s["en_in"],s["en_tg"],f[0],ce,rel,ce[0],ce[1],True,s["fa_in"],1),
                rec(k+"-fa","fa",i,s["fa_in"],s["fa_tg"],f[0],cf,rel,cf[0],cf[1],True,s["en_in"],1))
    for i,(en,tl,fa) in enumerate(TR):
        split = "val" if i % 5 == 4 else "train"; k = f"{split[:2]}-translation_of-{i:02d}"
        en_in=f"The English word {en} means the Persian word {tl}."; fa_in=f"کلمه انگلیسی {en} یعنی {fa}."
        add(split,
            rec(k+"-en","en",i,en_in,f"{cap(en)} is the translation of {tl}.","translation_pair",(en,fa),"translation_of",en,fa,True,fa_in,1),
            rec(k+"-fa","fa",i,fa_in,f"{en} ترجمه {fa} است.","translation_pair",(en,fa),"translation_of",en,fa,True,en_in,1))
    # negatives: mismatched targets within the same split, same relation
    neg_rels = ["is_a","part_of","used_for","located_at","causes","capable_of","antonym_of","synonym_of"]
    for rel in neg_rels:
        facts = F[rel]
        for split in ("train","val"):
            idx = [i for i in range(len(facts)) if (i % 5 == 4) == (split == "val")]
            true_b = {}
            for i in idx: true_b.setdefault(facts[i][1], set()).add(facts[i][2])
            for j, i in enumerate(idx):
                if j % 2: continue                       # every second fact gets a negative
                cand = None
                for off in range(len(idx)//2, len(idx)):
                    g = facts[idx[(j + off) % len(idx)]]
                    if g[2] == facts[i][2] or g[2] in true_b.get(facts[i][1], set()): continue
                    if (rel, facts[i][1], g[2]) in BAD: continue
                    if rel == "is_a" and g[5] == facts[i][5]: continue   # different domain group
                    cand = g; break
                if not cand: continue
                f = facts[i]; wrong = (f[0], f[1], cand[2], f[3], cand[4], cand[5] if rel=="capable_of" else f[5])
                s = sent(rel, wrong); s0 = sent(rel, f)
                ce, cf = s["ce"], s["cf"]
                k = f"{split[:2]}-neg-{rel}-{i:02d}"
                add(split,
                    rec(k+"-en","en",i,s["en_in"],"This statement is false.","negative_contradiction",ce,rel,ce[0],ce[1],False,s0["en_in"],-0.8),
                    rec(k+"-fa","fa",i,s["fa_in"],"این جمله نادرست است.","negative_contradiction",cf,rel,cf[0],cf[1],False,s0["fa_in"],-0.8))
    return train, val

def drop_dups(ex, other):
    bad = set()
    for e in ex:
        if e["input"] in other or (len(e["target"]) > 25 and e["target"] in other):
            bad.add(re.sub(r"-(en|fa)$", "", e["id"]))
    return [e for e in ex if re.sub(r"-(en|fa)$", "", e["id"]) not in bad], len(bad)

def doc(split, ex):
    return {"schema_version":"1.0","name":f"YCCA logic expanded v2 ({split})","language":"bilingual",
            "task":"semantic_learning","split":split,"examples":ex}

if __name__ == "__main__":
    out = sys.argv[1]
    tr, va = build()
    starter = set()
    for f in sys.argv[2:]:
        for e in json.load(open(f, encoding="utf8"))["examples"]:
            starter.add(e["input"]); starter.add(e["target"])
    tr, d1 = drop_dups(tr, starter); va, d2 = drop_dups(va, starter)
    print("dropped duplicate facts vs starter:", d1, d2)
    json.dump(doc("train",tr), open(f"{out}/nlc-logic-v2-train.json","w",encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump(doc("val",va),   open(f"{out}/nlc-logic-v2-val.json","w",encoding="utf8"), ensure_ascii=False, indent=1)
    print(len(tr), len(va))

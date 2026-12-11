# Yazdi-YCCA-APCA-Lab

Author: Alireza Pourhossein Yazdi (Alireza Yazdi)

آزمایشگاه پژوهشی YCCA-APCA: آموزش با دیتاست JSON سفارشی، حافظه تجربه، آزمایش کنترل‌شده چهار شرایط (A–D)، ابلیشن، آمار، گزارش علمی، و مطالعهٔ ظرفیت. همه‌چیز داخل مرورگر اجرا می‌شود و بدون سرور و آفلاین کار می‌کند.

## ساختار (تخت، بدون پوشه)

| فایل | کار |
|---|---|
| `index.html` | اپ کامل (کنسول YCCA + آزمایشگاه APCA) |
| `tests.html` | مجموعهٔ تست رگرسیون داخل مرورگر |
| `engine.html` + `bridge.js` | موتور پنهان (iframe) برای ویجت |
| `widget.js` | آیکون شناور و چت؛ تنها فایلی که در سایت‌های دیگر لود می‌شود |
| `demo.html` | صفحهٔ تست ویجت |
| `sw.js`, `manifest.webmanifest`, `pwa-*.png`, `apple-touch-icon.png`, `icon*.png/svg` | آفلاین و PWA و آیکون‌ها |
| `index-*.js`, `index-*.css`, `transformers.web-*.js`, `*.part00 / .part01 ...` | بیلد اپ و Transformers.js / ONNX؛ فایل wasm به چند تکه تقسیم شده و هنگام اجرا خودکار به هم چسبانده می‌شود |
| `SCHEMA.md`, `REPORT_TEMPLATE.md`, `CHANGELOG.md`, `MOBILE_GITHUB_PAGES_GUIDE.md` | مستندات |
| `strategy-selection-dataset.v2.json`, `experience-memory.v1.json` | نمونه دیتاست و حافظهٔ تجربه |

## کد نصب ویجت در هر سایت

```html
<script src="https://alirezasyazdi941-hash.github.io/YCCA-APCA/widget.js"
        data-lang="fa" data-title="Nononick AI"></script>
```

attributeهای اختیاری: `data-position` (`right`/`left`)، `data-model`، `data-model-host`، `data-autoload`، `data-mode` (`local`/`server`/`lite`)، `data-icon`، `data-engine`.

## انتشار

1. همهٔ فایل‌های این پوشه (از جمله همهٔ `.part*`) را در ریشهٔ ریپو آپلود کن.
2. Settings → Pages → Branch: `main` / root.
3. چند دقیقه بعد `index.html`، `tests.html` و `demo.html` را باز و تست کن.
4. اگر بعد از به‌روزرسانی نسخهٔ قدیمی دیده شد، یک بار صفحه را با `?v=` و عدد جدید باز کن تا Service Worker جدید فعال شود.

## نکته

وزن مدل زبانی Qwen روی گیت‌هاب نیست و از Hugging Face در مرورگر دانلود و کش می‌شود. جزئیات روش‌ها، فرمول‌ها و محدودیت‌های آزمایش‌ها در `SCHEMA.md` و `REPORT_TEMPLATE.md` و `CHANGELOG.md` آمده است.

## v5 — ترکیب با YCCA Neural Language Core (nlc.html)

فایل `nlc.html` همان مدل ترنسفورمر خودآموز (توکنایزر BPE فارسی/انگلیسی، Context Transformer، استدلال بازگشتی، حافظه‌ی عصبی، هد دامنه/رابطه/عدم‌قطعیت) است که اکنون کنار آزمایشگاه روی همان origin قرار دارد.

- از صفحه‌ی اصلی با دکمه‌ی «NLC» باز می‌شود؛ در آن مدل را آموزش بده. چک‌پوینت‌ها در IndexedDB با نام `ycca-neural-db` ذخیره می‌شوند.
- ویجت (`widget.js` → `engine.html` → `bridge.js`) برای هر پرسش، همزمان از آخرین چک‌پوینت NLC هم استنتاج می‌گیرد (`nlc.html?headless=1`) و دسته‌ی معنایی، عدم‌قطعیت و اندازه‌ی مدل را در بخش diagnostics پاسخ نشان می‌دهد.
- NLC پاسخ‌دهنده یا جایگزین Qwen نیست؛ نقش «نظر دوم» (دسته‌بندی، سنجش عدم‌قطعیت) دارد. اگر چک‌پوینتی نباشد، ویجت مثل قبل کار می‌کند.
- محدودیت: مرورگرها IndexedDB را برای iframeهای شخص‌ثالث جدا (partitioned) می‌کنند؛ ممکن است در سایت‌های دیگر چک‌پوینت دیده نشود و فقط روی خود origin گیت‌هاب کار کند.

### v5.1 — پیش‌تنظیم XL (~۵۰M) و دیتاست منطق

- در `nlc.html` پیش‌تنظیم **XL** با **۵۰٬۵۲۷٬۵۸۴ پارامتر** (d=640، ۸ لایه، FFN=2304، واژگان ۸۱۹۲) اضافه شد (اندازه‌گیری‌شده با خود کد). حافظه‌ی آموزش طبق برآورد خود برنامه ≈ ۷۷۱MB است؛ آموزش آن را روی کامپیوتر انجام بده، نه گوشی.
- `nlc-logic-train.json` (۵۰ نمونه) و `nlc-logic-val.json` (۱۲ نمونه): دیتاست دوزبانه‌ی نمونه با رابطه‌های منطقی (is_a, causes, part_of, antonym_of, …) و نمونه‌های منفی (label=false) در قالب schema v1.0. این‌ها فقط **نمونه‌ی قالب و تست خط لوله** هستند، نه داده‌ی کافی برای مدل ۵۰M.
- ذخیره‌ی چک‌پوینت **دستی** است: بعد از آموزش دکمه‌ی «Save Checkpoint» را بزن. ویجت از جدیدترین چک‌پوینت استفاده می‌کند.

### v5.3 — دیتاست بزرگ‌تر (`nlc-logic-v2-*.json`)

- `nlc-logic-v2-train.json` (۴۰۰ نمونه) و `nlc-logic-v2-val.json` (۹۸ نمونه)، دوزبانه، با ۹ نوع رابطه و نمونه‌های منفی (label=false).
- تقسیم بر اساس «حقیقت» انجام شده؛ هیچ حقیقتی هم در train و هم در val نیست.
- روش استفاده: در `nlc.html` تب Memory & Data → وارد کردن JSON → اول train، بعد val. سپس با پیش‌تنظیم SMALL حداقل ۳۰ تا ۴۰ epoch آموزش بده و نتیجه را با ستون «Train LM» و «Val (LM+Dom)» بخوان.
- با `gen_nlc_logic.py` می‌توان همین فایل‌ها را دوباره ساخت یا حقایق جدید اضافه کرد.

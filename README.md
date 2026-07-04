# موتور تشخیص سرقت ادبی و اسناد مشابه
### Semantic Duplicate & Near-Plagiarism Detection Engine

پروژهٔ سوم درس داده‌کاوی — دانشگاه صنعتی امیرکبیر (پلی‌تکنیک تهران)
دانشکدهٔ ریاضی و علوم کامپیوتر | استاد درس: دکتر فاطمه شاکری | بهار ۱۴۰۵

این پروژه یک ابزار خط‌فرمان (CLI) برای تشخیص اسناد مشابه، کپی‌شده یا
بازنویسی‌شده است. دو مسیر مستقل پیاده‌سازی و با هم مقایسه شده‌اند:

1. **Shingling + MinHash + LSH**
2. **TF-IDF Weighted SimHash**

هر دو الگوریتم (MinHash، LSH و SimHash) **از صفر** و بدون استفاده از
کتابخانه‌هایی مانند `datasketch` پیاده‌سازی شده‌اند؛ فقط از `numpy` و
`pandas` برای کارهای جانبی استفاده می‌شود.

---

## ۱. نصب و راه‌اندازی

```bash
python -m venv .venv
source .venv/bin/activate        # ویندوز: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

نصب با `-e .` باعث می‌شود دستور `plagiarism_engine.cli` به‌صورت ماژول
در دسترس باشد.

---

## ۲. ساختار پروژه

```
semantic-plagiarism-engine/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .github/workflows/tests.yml     # اجرای خودکار تست‌ها در CI
├── docs/
│   └── report.md                   # گزارش فنی پروژه
├── data/
│   └── sample_corpus/              # چند سند نمونه + یک CSV جفتی کوچک
├── src/plagiarism_engine/
│   ├── __init__.py
│   ├── preprocessing.py            # نرمال‌سازی، توکنایز، شینگل‌سازی
│   ├── minhash.py                  # MinHash از صفر + شباهت جاکارد دقیق
│   ├── lsh.py                      # Locality Sensitive Hashing
│   ├── simhash.py                  # TF-IDF Weighted SimHash از صفر
│   ├── dataset.py                  # بارگذاری پوشه/CSV
│   ├── evaluation.py               # معیارهای Precision/Recall/F1
│   └── cli.py                      # نقطهٔ ورود ابزار خط‌فرمان
├── notebooks/
│   └── exploration.ipynb
├── tests/
│   └── test_engine.py              # ۱۶ تست واحد (pytest)
└── outputs/
    ├── metrics.csv
    └── candidates.csv
```

> **توجه:** پوشه‌های `data/raw` و `data/processed` عمداً در پروژه ساخته
> نشده‌اند چون در `.gitignore` نادیده گرفته می‌شوند و قرار است داده‌های
> خام حجیم (مثل PAN-PC-11 یا Quora کامل) در آن‌جا و به‌صورت محلی قرار
> بگیرند، نه در گیت‌هاب.

---

## ۳. اجرای دستورهای CLI

### ۳.۱ مقایسهٔ دو فایل (`compare`)

```bash
python -m plagiarism_engine.cli compare \
  --file-a data/sample_corpus/doc_01.txt \
  --file-b data/sample_corpus/doc_02.txt \
  --output outputs/two_file_compare.json
```

خروجی شامل شباهت دقیق جاکارد، تخمین MinHash و شباهت SimHash است.

### ۳.۲ جست‌وجوی اسناد مشابه در یک پوشه (`corpus`)

```bash
python -m plagiarism_engine.cli corpus \
  --data data/sample_corpus \
  --threshold 0.05 \
  --shingle-size 3 \
  --num-bands 64 \
  --output outputs/candidates.csv
```

این دستور از LSH برای کاهش تعداد مقایسه‌ها از حالت همه‌به‌همه (O(n²))
استفاده می‌کند. **نکته دربارهٔ پارامترها:** افزایش `--num-bands` (با
ثابت نگه‌داشتن `--num-perm`) باعث می‌شود هر band کوتاه‌تر شود، بنابراین
احتمال برخورد در یک bucket مشترک بیشتر و **recall بالاتر** می‌رود (اما
احتمال false-positive هم افزایش می‌یابد). این دقیقاً همان S-curve معروف
LSH است که باید در گزارش تحلیل شود.

### ۳.۳ ارزیابی روی دیتاست جفتی برچسب‌دار (`pairs`)

```bash
python -m plagiarism_engine.cli pairs \
  --pairs data/sample_corpus/sample_pairs.csv \
  --text-col-a question1 \
  --text-col-b question2 \
  --label-col is_duplicate \
  --limit 5000 \
  --output outputs/metrics.csv
```

برای دیتاست واقعی Quora Question Pairs یا Stack Exchange Duplicates،
فقط کافی است فایل CSV را در `data/raw/` قرار دهید (این پوشه در گیت
نادیده گرفته می‌شود) و مسیر آن را به `--pairs` بدهید.

---

## ۴. اجرای تست‌ها

```bash
pytest -v
```

۱۶ تست واحد برای preprocessing، MinHash، LSH و SimHash نوشته شده که
صحت پیاده‌سازی از صفر، قطعیت (determinism) با seed ثابت، و رفتار مورد
انتظار برای اسناد مشابه/نامشابه را بررسی می‌کنند.

---

## ۵. دیتاست‌های پیشنهادی

- **[PAN-PC-11](https://zenodo.org/)** — دیتاست اصلی و استاندارد تشخیص سرقت ادبی.
- **Stack Exchange Duplicates** (Hugging Face) — جایگزین سبک‌تر.
- **Quora Question Pairs** — بیش از ۴۰۰هزار جفت سؤال برچسب‌دار، مناسب دستور `pairs`.

---

## ۶. محدودیت‌ها و نکات مهم پروژه

- پیاده‌سازی اصلی MinHash / LSH / SimHash از صفر است؛ کتابخانه‌های آماده
  مانند `datasketch` استفاده نشده‌اند.
- این نسخه صرفاً CLI است و رابط گرافیکی/وب/Streamlit ندارد.
- داده خام حجیم نباید در مخزن گیت‌هاب قرار گیرد (نگاه کنید به `.gitignore`).
- گزارش فنی کامل (شامل تحلیل خطا) در `docs/report.md` قرار دارد.

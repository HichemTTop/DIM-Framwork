#!/usr/bin/env python3
"""make_colab_zip.py -- packs code + cleaned data into paper_joint_nlp.zip for train_bert_colab.ipynb.
Upload the zip to the top level of My Drive. Run data_integrity.py first."""
import glob
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "colab_upload", "paper_joint_nlp.zip")
files = {f"paper_joint_nlp/code/{os.path.basename(f)}": f
         for f in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.yaml"))
         + [os.path.join(HERE, "README.md"), os.path.join(HERE, "train_bert_colab.ipynb")]}
for name in ("welfake_clean.csv", "splits.csv"):
    f = os.path.join(HERE, "data", name)
    if not os.path.exists(f):
        raise SystemExit(f"missing {f} -- run data_integrity.py first")
    files[f"paper_joint_nlp/data/{name}"] = f
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, f in sorted(files.items()):
        z.write(f, arc)
print(f"wrote {OUT} ({os.path.getsize(OUT) / 2**20:.0f} MB, {len(files)} files)")

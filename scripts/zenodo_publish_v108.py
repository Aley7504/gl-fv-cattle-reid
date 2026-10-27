# -*- coding: utf-8 -*-
"""Publish v1.0.8 as a new version of the existing gl-fv-cattle-reid record.

Order matters: the stray draft created earlier is deleted first, then a new version of the
concept record is created, the bundle uploaded, metadata set, read back and asserted, and
only then published. If any assertion fails, nothing is published.
"""
import json
import os
import sys

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Accept": "application/json"}
API = "https://zenodo.org/api"
TOKEN = os.environ.get("ZENODO_TOKEN")
if not TOKEN:
    sys.exit("ZENODO_TOKEN not set")
H = dict(UA); H["Authorization"] = "Bearer %s" % TOKEN

CONCEPT_RECORD = "23585335"      # v1.0.6, concept 23531193
STRAY_DRAFT = "23680114"         # the deposition created by mistake, unpublished
BUNDLE = r"D:\CowReID_Paper\release\gl-fv-cattle-reid\dist\gl-fv-cattle-reid-v1.0.8.zip"
VERSION = "1.0.8"
DESCRIPTION = (
    "Code, frozen splits and codebooks, trained checkpoints, and the machine-readable outputs behind the tables "
    "of the manuscript on fixed-weight global-local Fisher Vector fusion for cattle face re-identification. "
    "<br><br>New in 1.0.8: the scripts for the PCA/GMM sensitivity (Table S8), the SIFT baseline (Table S9) and "
    "the fusion-rule comparison (Table S10), together with the per-query ranks of the Global, Local, fused and "
    "max rules on the CFF endpoint. All of them read frozen artefacts and retrain nothing; the fusion-rule script "
    "reproduces the sealed ranks to 1e-9 and aborts otherwise. A duplicated section in the README was removed and "
    "the stage-S6 interval wording was corrected."
    "<br><br>Farm frame images are archived separately (doi:10.5281/zenodo.23529142). Licence CC BY-NC 4.0."
)

# 1  delete the stray unpublished draft
r = requests.delete("%s/deposit/depositions/%s" % (API, STRAY_DRAFT), headers=H, timeout=60)
print("delete stray draft %s -> %s" % (STRAY_DRAFT, r.status_code))

# 2  new version of the existing record
r = requests.post("%s/records/%s/versions" % (API, CONCEPT_RECORD), headers=H, timeout=120)
if r.status_code >= 300:
    sys.exit("version creation failed: %s %s" % (r.status_code, r.text[:400]))
dep = r.json()
dep_id = dep["id"]
print("new version draft: %s" % dep_id)

# 3  upload
bucket = dep["links"]["bucket"]
name = os.path.basename(BUNDLE)
with open(BUNDLE, "rb") as f:
    r = requests.put("%s/%s" % (bucket, name), headers=H, data=f, timeout=1800)
if r.status_code >= 300:
    sys.exit("upload failed: %s %s" % (r.status_code, r.text[:400]))
print("uploaded %s" % name)

# 4  metadata, keeping the creators and title of the existing record
meta = dep["metadata"]
meta["version"] = VERSION
meta["description"] = DESCRIPTION
meta["publication_date"] = __import__("datetime").date.today().isoformat()
r = requests.put("%s/deposit/depositions/%s" % (API, dep_id), headers=H,
                 json={"metadata": meta}, timeout=120)
if r.status_code >= 300:
    sys.exit("metadata update failed: %s %s" % (r.status_code, r.text[:400]))

# 5  read back and assert before publishing
chk = requests.get("%s/deposit/depositions/%s" % (API, dep_id), headers=H, timeout=60).json()
files = [f.get("filename") or f.get("key") for f in chk.get("files", [])]
checks = {
    "version_is_1_0_8": chk["metadata"].get("version") == VERSION,
    "file_present": name in files,
    "title_kept": "gl-fv-cattle-reid" in (chk["metadata"].get("title") or ""),
    "creators_kept": len(chk["metadata"].get("creators", [])) >= 2,
    "licence_kept": bool(chk["metadata"].get("license")),
}
print("checks:", checks)
print("files:", files)
if not all(checks.values()):
    sys.exit("STOP: verification failed, nothing published")

# 6  publish
r = requests.post("%s/deposit/depositions/%s/actions/publish" % (API, dep_id), headers=H, timeout=180)
if r.status_code >= 300:
    sys.exit("publish failed: %s %s" % (r.status_code, r.text[:400]))
out = r.json()
print("PUBLISHED")
print("version DOI:", out.get("doi"))
print("concept DOI:", out.get("conceptdoi"))
print("record:", out.get("links", {}).get("self_html") or out.get("links", {}).get("html"))
json.dump({"deposition": dep_id, "doi": out.get("doi"), "conceptdoi": out.get("conceptdoi"),
           "version": VERSION, "checks": checks},
          open(os.path.join(os.path.dirname(BUNDLE), "..", "zenodo_v1.0.8_result.json"), "w",
               encoding="utf-8"), ensure_ascii=False, indent=1)

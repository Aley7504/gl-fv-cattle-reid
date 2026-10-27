# -*- coding: utf-8 -*-
"""Continue from draft 23680138: upload via the legacy files endpoint, set metadata,
verify, publish.
"""
import datetime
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

DEP = "23680138"
BUNDLE = r"D:\CowReID_Paper\release\gl-fv-cattle-reid\dist\gl-fv-cattle-reid-v1.0.8.zip"
NAME = os.path.basename(BUNDLE)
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

dep = requests.get("%s/deposit/depositions/%s" % (API, DEP), headers=H, timeout=60).json()
print("draft %s links: %s" % (DEP, sorted(dep.get("links", {}).keys())))

# upload through the legacy endpoint (multipart), which every API version accepts
with open(BUNDLE, "rb") as f:
    r = requests.post("%s/deposit/depositions/%s/files" % (API, DEP), headers=H,
                      files={"file": (NAME, f, "application/zip")}, timeout=1800)
if r.status_code >= 300:
    sys.exit("upload failed: %s %s" % (r.status_code, r.text[:400]))
print("uploaded:", r.json().get("filename") or r.json().get("key"))

meta = dep["metadata"]
meta["version"] = VERSION
meta["description"] = DESCRIPTION
meta["publication_date"] = datetime.date.today().isoformat()
r = requests.put("%s/deposit/depositions/%s" % (API, DEP), headers=H, json={"metadata": meta}, timeout=120)
if r.status_code >= 300:
    sys.exit("metadata update failed: %s %s" % (r.status_code, r.text[:400]))

chk = requests.get("%s/deposit/depositions/%s" % (API, DEP), headers=H, timeout=60).json()
files = [f.get("filename") or f.get("key") for f in chk.get("files", [])]
checks = {
    "version_is_1_0_8": chk["metadata"].get("version") == VERSION,
    "file_present": NAME in files,
    "title_kept": "gl-fv-cattle-reid" in (chk["metadata"].get("title") or ""),
    "creators_kept": len(chk["metadata"].get("creators", [])) >= 2,
    "licence_kept": bool(chk["metadata"].get("license")),
}
print("checks:", checks)
print("files:", files)
if not all(checks.values()):
    sys.exit("STOP: verification failed, nothing published")

r = requests.post("%s/deposit/depositions/%s/actions/publish" % (API, DEP), headers=H, timeout=180)
if r.status_code >= 300:
    sys.exit("publish failed: %s %s" % (r.status_code, r.text[:400]))
out = r.json()
print("PUBLISHED")
print("version DOI:", out.get("doi"))
print("concept DOI:", out.get("conceptdoi"))
json.dump({"deposition": DEP, "doi": out.get("doi"), "conceptdoi": out.get("conceptdoi"),
           "version": VERSION, "checks": checks},
          open(r"D:\CowReID_Paper\release\gl-fv-cattle-reid\zenodo_v1.0.8_result.json", "w",
               encoding="utf-8"), ensure_ascii=False, indent=1)

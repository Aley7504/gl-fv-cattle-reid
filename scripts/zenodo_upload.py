# -*- coding: utf-8 -*-
"""Upload a file to Zenodo. Requires ZENODO_TOKEN in the environment.

Two modes:
  new deposition   --file X                 creates a fresh deposition
  new version      --file X --record-id N   creates a new version of an existing record

Nothing is published unless --publish is passed, so a dry run leaves a draft deposition that
can be inspected in the web UI before it goes live.

Examples
  set ZENODO_TOKEN=...        (PowerShell: $env:ZENODO_TOKEN="...")
  python zenodo_upload.py --file artifacts/farm_frames_528.zip --record-id 23529142 --publish
"""
import argparse
import json
import os
import sys

try:
    import requests
except ImportError:
    sys.exit("requests is not installed. pip install requests")

BASE = "https://zenodo.org/api"
SANDBOX = "https://sandbox.zenodo.org/api"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--record-id", default=None, help="existing record to version")
    ap.add_argument("--title", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--creators", default="Lü, Baipuhan; Liang, Wei")
    ap.add_argument("--license", default="cc-by-nc-4.0")
    ap.add_argument("--keywords", default="cattle face; re-identification; farm video")
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--upload-type", default="software", choices=["software", "dataset"])
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("ZENODO_TOKEN is not set. Create one at https://zenodo.org/account/settings/applications/ "
                 "(scopes: deposit:write, deposit:actions) and set it in the environment.")

    api = SANDBOX if args.sandbox else BASE
    # zenodo.org filters non-browser user agents with 403, so send one
    h = {"Authorization": "Bearer %s" % token,
         "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}

    if not os.path.isfile(args.file):
        sys.exit("file not found: %s" % args.file)

    if args.record_id:
        r = requests.post("%s/records/%s/versions" % (api, args.record_id), headers=h, timeout=60)
        if r.status_code >= 300:
            sys.exit("version creation failed: %s %s" % (r.status_code, r.text[:400]))
        dep = r.json()
    else:
        r = requests.post("%s/deposit/depositions" % api, headers=h, json={}, timeout=60)
        if r.status_code >= 300:
            sys.exit("deposition creation failed: %s %s" % (r.status_code, r.text[:400]))
        dep = r.json()

    dep_id = dep["id"]
    bucket = dep.get("links", {}).get("bucket")
    if not bucket:
        sys.exit("deposition returned no file bucket; response was %s" % json.dumps(dep)[:300])

    name = os.path.basename(args.file)
    with open(args.file, "rb") as f:
        r = requests.put("%s/%s" % (bucket, name), headers=h, data=f, timeout=1800)
    if r.status_code >= 300:
        sys.exit("upload failed: %s %s" % (r.status_code, r.text[:400]))
    print("uploaded %s -> %s" % (name, r.json().get("key", name)))

    creators = []
    for item in args.creators.split(";"):
        item = item.strip()
        if not item:
            continue
        if "," in item:
            fam, giv = [x.strip() for x in item.split(",", 1)]
        else:
            fam, giv = item, ""
        creators.append({"name": ("%s, %s" % (fam, giv)).strip(", ")})

    meta = {"metadata": {
        "title": args.title,
        "upload_type": args.upload_type,
        "description": args.description or args.title,
        "creators": creators,
        "license": args.license,
        "keywords": [k.strip() for k in args.keywords.split(";") if k.strip()],
        "access_right": "open",
    }}
    r = requests.put("%s/deposit/depositions/%s" % (api, dep_id), headers=h, json=meta, timeout=120)
    if r.status_code >= 300:
        sys.exit("metadata update failed: %s %s" % (r.status_code, r.text[:400]))

    print("deposition %s, draft: %s" % (dep_id, dep.get("links", {}).get("html")))

    if args.publish:
        r = requests.post("%s/deposit/depositions/%s/actions/publish" % (api, dep_id), headers=h, timeout=120)
        if r.status_code >= 300:
            sys.exit("publish failed: %s %s" % (r.status_code, r.text[:400]))
        doi = r.json().get("doi")
        print("PUBLISHED. DOI: %s" % doi)
    else:
        print("draft only; pass --publish to make it public")


if __name__ == "__main__":
    main()

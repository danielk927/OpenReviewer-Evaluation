import openreview
import random
from collections import defaultdict

client = openreview.api.OpenReviewClient(baseurl='https://api2.openreview.net')

VENUES = {
    "ICLR2025":    "ICLR.cc/2025/Conference",
    "ICML2025":    "ICML.cc/2025/Conference",
    "NeurIPS2025": "NeurIPS.cc/2025/Conference",
}

STRATA_KEYWORDS = {
    "Accept (oral)":      ["oral"],
    "Accept (spotlight)": ["spotlight"],
    "Accept (poster)":    ["poster"],
    "Reject":             ["submitted to"],   # ← this is how rejections appear
}

SAMPLES_PER_STRATUM = 10

def classify(venue_str):
    v = venue_str.lower()
    for stratum, keywords in STRATA_KEYWORDS.items():
        if any(k in v for k in keywords):
            return stratum
    return None

def stratified_sample_venue(venue_name, venue_id):
    print(f"\n{'='*50}")
    print(f"Fetching {venue_name}...")

    submissions = client.get_all_notes(invitation=f"{venue_id}/-/Submission")
    print(f"  Total submissions: {len(submissions)}")

    # print a few venue values so we can see what they look like
    print("  Sample venue values:")
    for s in submissions[:5]:
        venue = s.content.get("venue", {})
        if isinstance(venue, dict):
            venue = venue.get("value", "")
        print(f"    '{venue}'")

    buckets = defaultdict(list)
    for s in submissions:
        venue = s.content.get("venue", {})
        if isinstance(venue, dict):
            venue = venue.get("value", "")
        stratum = classify(str(venue))
        if stratum:
            buckets[stratum].append(s)

    print(f"  Stratum counts:")
    for stratum, papers in buckets.items():
        print(f"    {stratum}: {len(papers)}")

    sampled = {}
    for stratum in STRATA_KEYWORDS:
        available = buckets.get(stratum, [])
        if len(available) < SAMPLES_PER_STRATUM:
            print(f"  ⚠️  {stratum}: only {len(available)} available")
            sampled[stratum] = available
        else:
            sampled[stratum] = random.sample(available, SAMPLES_PER_STRATUM)

    return sampled

def print_results(venue_name, sampled):
    print(f"\n--- {venue_name} Sample ---")
    for stratum, papers in sampled.items():
        print(f"\n  [{stratum}]")
        for p in papers:
            title = p.content.get("title", {})
            title = title.get("value", title) if isinstance(title, dict) else title
            print(f"    - {title}")
            print(f"      https://openreview.net/forum?id={p.id}")

for venue_name, venue_id in VENUES.items():
    try:
        sampled = stratified_sample_venue(venue_name, venue_id)
        print_results(venue_name, sampled)
    except Exception as e:
        print(f"  ❌ Error: {e}")
        
import requests
import os

def download_pdfs(sampled, venue_name):
    os.makedirs("pdfs", exist_ok=True)
    for stratum, papers in sampled.items():
        for p in papers:
            pdf_val = p.content.get("pdf", {})
            pdf_path = pdf_val.get("value", "") if isinstance(pdf_val, dict) else pdf_val
            if not pdf_path:
                print(f"  ⚠️  No PDF found for {p.id}")
                continue
            url = f"https://openreview.net{pdf_path}"
            filename = f"pdfs/{venue_name}_{stratum.replace(' ', '_').replace('(', '').replace(')', '')}_{p.id}.pdf"
            print(f"  Downloading {filename}...")
            r = requests.get(url)
            with open(filename, "wb") as f:
                f.write(r.content)
            print(f"  ✓ Saved {filename}")

# call it for each venue after sampling
for venue_name, venue_id in VENUES.items():
    try:
        sampled = stratified_sample_venue(venue_name, venue_id)
        print_results(venue_name, sampled)
        download_pdfs(sampled, venue_name)   # ← actually calls the function
    except Exception as e:
        print(f"  ❌ Error: {e}")
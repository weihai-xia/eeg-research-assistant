"""Download open-access EEG papers from OpenAlex by focused research area."""

import json
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

CATEGORIES = [
    ("cross_domain_adaptation", "EEG cross-subject domain adaptation", 5),
    ("source_free_adaptation", "source-free test-time adaptation EEG", 3),
    ("riemannian_geometry", "Riemannian geometry EEG", 3),
    ("hyperbolic_representation", "hyperbolic representation learning EEG", 3),
    ("domain_normalization", "domain-specific batch normalization EEG", 3),
    ("motor_imagery_ssvep", "motor imagery SSVEP EEG transfer learning", 4),
    ("emotion_intracranial", "EEG emotion recognition intracranial EEG", 4),
    # More focused topics for the larger retrieval benchmark.
    ("eeg_attention", "EEG channel spatial temporal attention transformer", 8),
    ("eeg_attention_domain", "attention EEG cross-subject domain adaptation", 5),
    ("eeg_attention_interpretability", "interpretable attention EEG decoding", 4),
    ("hyperbolic_eeg", "hyperbolic neural network EEG embeddings", 8),
    ("hyperbolic_eeg_multimodal", "hyperbolic multimodal EEG representation", 4),
    ("hyperbolic_eeg_domain", "hyperbolic domain adaptation EEG", 4),
    # Priority papers and adjacent multimodal methods requested for the
    # attention/hyperbolic benchmark.
    ("priority_hyperbolic_attention", "Hyperbolic Attention Networks", 2),
    ("priority_fully_hyperbolic", "Fully Hyperbolic Neural Networks", 2),
    ("priority_cross_attention", "EEG peripheral physiological signals cross attention", 3),
    ("priority_eye_tracking", "EEG eye tracking multimodal emotion recognition", 3),
    ("priority_fnirs_attention", "EEG fNIRS cross modal attention BCI", 3),
    ("priority_missing_modality", "multimodal physiological signal fusion missing modality", 3),
    ("priority_subject_independent", "subject independent multimodal EEG emotion recognition", 3),
    ("priority_riemannian_alignment", "Riemannian alignment EEG domain adaptation", 3),
    ("priority_hyperbolic_transformer", "hyperbolic transformer residual normalization", 3),
    ("priority_hyperbolic_cross_attention", "hyperbolic cross attention multimodal learning", 3),
]

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data" / "papers"
CATALOG = ROOT / "data" / "papers_catalog.jsonl"
API = "https://api.openalex.org/works"


def get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "EEG-Research-Assistant/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def safe_name(title: str, work_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title).strip("-").lower()[:100]
    return f"{slug}-{work_id.rsplit('/', 1)[-1]}.pdf"


def main() -> None:
    PAPERS.mkdir(parents=True, exist_ok=True)
    existing_dois = set()
    existing_categories: dict[str, int] = {}
    if CATALOG.exists():
        for line in CATALOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                existing_dois.add(item.get("doi"))
                category = str(item.get("category", ""))
                existing_categories[category] = existing_categories.get(category, 0) + 1

    downloaded = 0
    with CATALOG.open("a", encoding="utf-8") as catalog:
        for category, query, target in CATEGORIES:
            params = urlencode(
                {
                    "search": query,
                    "filter": "open_access.is_oa:true,has_fulltext:true",
                    "per-page": 50,
                    "select": "id,title,doi,publication_year,open_access,best_oa_location",
                }
            )
            works = get_json(f"{API}?{params}").get("results", [])
            category_count = existing_categories.get(category, 0)
            if category_count >= target:
                print(f"CATEGORY {category}: already has {category_count}/{target}")
                continue
            for work in works:
                if category_count >= target:
                    break
                doi = work.get("doi")
                if doi in existing_dois:
                    continue
                location = work.get("best_oa_location") or {}
                pdf_url = location.get("pdf_url")
                if not pdf_url:
                    continue
                title = work.get("title") or "untitled"
                filename = safe_name(title, work["id"])
                destination = PAPERS / filename
                try:
                    request = Request(pdf_url, headers={"User-Agent": "EEG-Research-Assistant/0.1"})
                    with urlopen(request, timeout=60) as response:
                        payload = response.read()
                    if not payload.startswith(b"%PDF"):
                        continue
                    destination.write_bytes(payload)
                except (OSError, URLError) as error:
                    print(f"SKIP {title}: {error}")
                    continue

                metadata = {
                    "category": category,
                    "title": title,
                    "doi": doi,
                    "openalex_id": work.get("id"),
                    "year": work.get("publication_year"),
                    "pdf_url": pdf_url,
                    "file": filename,
                }
                catalog.write(json.dumps(metadata, ensure_ascii=False) + "\n")
                catalog.flush()
                existing_dois.add(doi)
                category_count += 1
                existing_categories[category] = category_count
                downloaded += 1
                print(f"DOWNLOADED [{category}] {category_count}/{target}: {title}")
                time.sleep(0.2)
            print(f"CATEGORY {category}: downloaded {category_count}/{target}")
    print(f"TOTAL DOWNLOADED: {downloaded}")


if __name__ == "__main__":
    main()

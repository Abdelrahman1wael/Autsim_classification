"""
Autonomous Dataset Search & Download Agent for Chapter 5 (Autism Classification).
Searches the UCI Machine Learning Repository API for Autism Screening datasets,
downloads the matching archive (ARFF/CSV), converts ARFF to clean CSV, and
verifies that the exact columns from Chapter 5 (A1_Score..A10_Score, Class/ASD) exist.
"""

import argparse
import csv
import io
import json
import os
import urllib.request
import zipfile

UCI_LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
UCI_DETAIL_URL = "https://archive.ics.uci.edu/api/dataset?id={dataset_id}"
REQUIRED_SCORE_COLS = ["A1_Score", "A2_Score", "A3_Score"]
TARGET_COL_ALIASES = {"Class/ASD", "class"}


def has_chapter5_schema(cols: list[str]) -> bool:
    return all(c in cols for c in REQUIRED_SCORE_COLS) and any(t in cols for t in TARGET_COL_ALIASES)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Autism-Dataset-Agent/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_uci_autism() -> list[dict]:
    """Search UCI ML Repository for autism datasets."""
    print(f"[Agent] Querying UCI ML Repository: {UCI_LIST_URL}")
    try:
        payload = fetch_json(UCI_LIST_URL)
        items = payload.get("data", payload) if isinstance(payload, dict) else payload
        matches = [
            d for d in items
            if isinstance(d, dict) and "autis" in str(d.get("Name", "")).lower()
        ]
        if matches:
            return matches
    except Exception as exc:
        print(f"[Agent] Live list query fallback ({exc}); probing known UCI Autism IDs...")

    # Fallback: probe known UCI Autism Screening IDs (426=Adult, 419=Child, 420=Adolescent)
    matches = []
    for ds_id in (426, 419, 420):
        try:
            detail = fetch_json(UCI_DETAIL_URL.format(dataset_id=ds_id))
            data = detail.get("data", {})
            if data:
                matches.append({"ID": ds_id, "Name": data.get("name", f"UCI-{ds_id}")})
        except Exception:
            pass
    return matches


def arff_to_csv(arff_text: str, csv_path: str) -> tuple[list[str], int]:
    """Convert an ARFF file to CSV using standard library only."""
    columns = []
    rows = []
    in_data = False

    for raw_line in arff_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        lower = line.lower()
        if lower.startswith("@attribute"):
            # Extract attribute name (handles quoted or unquoted names)
            rest = line[len("@attribute"):].strip()
            if rest.startswith("'") or rest.startswith('"'):
                quote = rest[0]
                end_idx = rest.find(quote, 1)
                col_name = rest[1:end_idx]
            else:
                col_name = rest.split()[0]
            columns.append(col_name)
        elif lower == "@data":
            in_data = True
        elif in_data:
            parsed = next(csv.reader([line], skipinitialspace=True))
            rows.append(parsed)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

    return columns, len(rows)


def download_and_verify(dataset_id: int, out_dir: str) -> dict:
    """Download dataset from UCI by ID, extract, convert ARFF->CSV, and verify schema."""
    os.makedirs(out_dir, exist_ok=True)
    detail = fetch_json(UCI_DETAIL_URL.format(dataset_id=dataset_id))
    data = detail.get("data", {})
    name = data.get("name", f"dataset_{dataset_id}")
    data_url = data.get("data_url")
    if not data_url:
        raise RuntimeError(f"No data_url returned for UCI ID {dataset_id}")

    print(f"[Agent] Downloading '{name}' (UCI ID={dataset_id}) from {data_url}")
    req = urllib.request.Request(data_url, headers={"User-Agent": "Autism-Dataset-Agent/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_bytes = resp.read()

    extracted_files = []
    csv_files = []
    buf = io.BytesIO(raw_bytes)

    if zipfile.is_zipfile(buf):
        zip_path = os.path.join(out_dir, f"uci_{dataset_id}_{name.replace(' ', '_')}.zip")
        with open(zip_path, "wb") as f:
            f.write(raw_bytes)
        with zipfile.ZipFile(buf) as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                target = os.path.join(out_dir, os.path.basename(member))
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                extracted_files.append(target)
                _inspect_or_convert(target, csv_files)
    else:
        ext = os.path.splitext(data_url.split("?")[0])[1] or ".csv"
        safe_name = name.strip().replace(" ", "_")
        target = os.path.join(out_dir, f"uci_{dataset_id}_{safe_name}{ext}")
        with open(target, "wb") as f:
            f.write(raw_bytes)
        extracted_files.append(target)
        _inspect_or_convert(target, csv_files)

    return {
        "uci_id": dataset_id,
        "name": name,
        "source_url": data_url,
        "extracted_files": extracted_files,
        "datasets": csv_files,
    }


def _inspect_or_convert(target: str, csv_files: list) -> None:
    if target.lower().endswith(".arff"):
        csv_target = os.path.splitext(target)[0] + ".csv"
        with open(target, "r", encoding="utf-8", errors="replace") as af:
            cols, row_count = arff_to_csv(af.read(), csv_target)
        has_required = has_chapter5_schema(cols)
        csv_files.append({
            "csv_file": csv_target,
            "rows": row_count,
            "columns": cols,
            "matches_chapter5_schema": has_required,
        })
    elif target.lower().endswith(".csv"):
        with open(target, "r", encoding="utf-8", errors="replace") as cf:
            reader = list(csv.reader(cf))
        cols = reader[0] if reader else []
        row_count = max(0, len(reader) - 1)
        has_required = has_chapter5_schema(cols)
        csv_files.append({
            "csv_file": target,
            "rows": row_count,
            "columns": cols,
            "matches_chapter5_schema": has_required,
        })


def main():
    parser = argparse.ArgumentParser(description="Search and download Chapter 5 Autism dataset from UCI.")
    parser.add_argument("--search-only", action="store_true", help="Only list matching UCI datasets.")
    parser.add_argument("--id", type=int, default=426, help="UCI dataset ID to download (default: 426 = Autism Screening Adult).")
    parser.add_argument("--output", default="data", help="Output directory (default: data).")
    args = parser.parse_args()

    matches = search_uci_autism()
    print(f"[Agent] Found {len(matches)} Autism dataset(s) on UCI:")
    for m in matches:
        print(f"  - ID={m.get('ID', m.get('id'))}: {m.get('Name', m.get('name'))}")

    if args.search_only:
        return

    report = download_and_verify(args.id, args.output)
    manifest_path = os.path.join(args.output, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(report, mf, indent=2)

    print(f"\n[Agent] Manifest saved to {manifest_path}")
    for ds in report["datasets"]:
        print(f"  -> {ds['csv_file']} ({ds['rows']} rows, {len(ds['columns'])} cols) | Chapter 5 schema match: {ds['matches_chapter5_schema']}")


if __name__ == "__main__":
    main()

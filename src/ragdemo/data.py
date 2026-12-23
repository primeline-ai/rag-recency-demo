"""Load the public BEIR SciFact test collection."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import requests

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def load_scifact(data_dir: Path = Path("data")) -> tuple[dict, dict, dict]:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "scifact.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with requests.get(URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with partial.open("wb") as output:
                for chunk in response.iter_content(chunk_size=65536):
                    output.write(chunk)
        with ZipFile(partial) as downloaded:
            if downloaded.testzip() is not None:
                raise ValueError("SciFact archive failed its CRC check")
        partial.replace(archive)

    with ZipFile(archive) as dataset:
        with dataset.open("scifact/corpus.jsonl") as source:
            docs = {}
            for line in source:
                row = json.loads(line)
                docs[row["_id"]] = row["title"] + " " + row["text"]
        qrels = {}
        with dataset.open("scifact/qrels/test.tsv") as source:
            reader = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8"), delimiter="\t")
            for row in reader:
                relevant = qrels.setdefault(row["query-id"], {})
                if int(row["score"]) > 0:
                    relevant[row["corpus-id"]] = 1
        queries = {}
        with dataset.open("scifact/queries.jsonl") as source:
            for line in source:
                row = json.loads(line)
                if row["_id"] in qrels:
                    queries[row["_id"]] = row["text"]

    if set(queries) != set(qrels):
        raise ValueError("SciFact qrels reference missing queries")
    if any(doc_id not in docs for relevant in qrels.values() for doc_id in relevant):
        raise ValueError("SciFact qrels reference missing documents")
    return docs, queries, qrels

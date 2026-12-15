"""
Stable IDs for vector chunks, so re-ingesting the same file overwrites instead of duplicating.

    ids = make_ids(chunks)                       # e.g. 'company_it_handbook.md-0003'
    store.add_documents(chunks, ids=ids)         # same ID -> same vector is overwritten
    store.delete(ids=stale_ids(chunks))          # removes leftovers if a file got shorter
"""
import re
from collections import defaultdict
from pathlib import Path


def _source_name(chunk):
    src = str(chunk.metadata.get("source", "unknown")).replace("\\", "/")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(src).name)  # Pinecone IDs must be plain ASCII
    return name[:100] or "unknown"


def make_ids(chunks):
    counters = defaultdict(int)
    ids = []
    for chunk in chunks:
        name = _source_name(chunk)
        ids.append(f"{name}-{counters[name]:04d}")
        counters[name] += 1
    return ids


def stale_ids(chunks, headroom=300):
    """IDs just past the last chunk of each file. Deleting IDs that do not exist is harmless."""
    counts = defaultdict(int)
    for chunk in chunks:
        counts[_source_name(chunk)] += 1
    return [f"{name}-{i:04d}" for name, n in counts.items() for i in range(n, n + headroom)]
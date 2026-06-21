"""Build FAISS index from the full 100K candidate dataset.

Uses batch embedding to avoid memory issues and provides progress logging.
Writes to data/index/candidates.index.faiss and data/index/candidates.metadata.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from app.services.embeddings import EmbeddingService
from app.services.indexer import build_faiss_index, save_index, save_metadata
from pipelines.build_candidate_index import iter_normalized_candidates, candidate_embedding_text

# ── Paths ──
input_path  = Path("data/processed/candidates.normalized.jsonl")
output_dir  = Path("data/index")
index_path  = output_dir / "candidates.index.faiss"
meta_path   = output_dir / "candidates.metadata.json"

print(f"os.getcwd() = {os.getcwd()}")
print(f"input_path  = {input_path.resolve()}")
print(f"output_dir  = {output_dir.resolve()}")
print(f"index_path  = {index_path.resolve()}")
print(f"meta_path   = {meta_path.resolve()}")

# ── Load records ──
print(f"\n[1/5] Loading records from {input_path}...")
t0 = time.time()
records = list(iter_normalized_candidates(input_path))
print(f"  Loaded {len(records)} records in {time.time()-t0:.1f}s")

if len(records) < 1000:
    print(f"  *** WARNING: Only {len(records)} records loaded. Expected 100K+. ***")

# ── Extract texts ──
print(f"\n[2/5] Extracting embedding texts...")
t0 = time.time()
texts = [candidate_embedding_text(r) for r in records]
print(f"  Extracted {len(texts)} texts in {time.time()-t0:.1f}s")

# ── Embed in batches ──
print(f"\n[3/5] Embedding {len(texts)} texts (batch_size=256)...")
embedder = EmbeddingService(model_name="all-MiniLM-L6-v2")

BATCH_SIZE = 256
all_embeddings = []
t0 = time.time()
for batch_start in range(0, len(texts), BATCH_SIZE):
    batch_end = min(batch_start + BATCH_SIZE, len(texts))
    batch_texts = texts[batch_start:batch_end]
    batch_embeddings = embedder.embed_texts(batch_texts)
    all_embeddings.append(batch_embeddings)
    done = batch_end
    pct = done / len(texts) * 100
    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0
    eta = (len(texts) - done) / rate if rate > 0 else 0
    print(f"  Batch {batch_start//BATCH_SIZE + 1}: {done}/{len(texts)} ({pct:.0f}%) "
          f"rate={rate:.0f}/s ETA={eta:.0f}s")

embeddings = np.vstack(all_embeddings)
print(f"  Final embeddings shape: {embeddings.shape} (total time: {time.time()-t0:.1f}s)")

# ── Build FAISS index ──
print(f"\n[4/5] Building FAISS index...")
t0 = time.time()
index = build_faiss_index(embeddings)
print(f"  Index built: ntotal={index.ntotal} (took {time.time()-t0:.1f}s)")

# ── Save ──
print(f"\n[5/5] Saving index and metadata...")
output_dir.mkdir(parents=True, exist_ok=True)

print(f"  Writing index to: {index_path.resolve()}")
t0 = time.time()
save_index(index, index_path)
print(f"  Index saved: {index_path.stat().st_size} bytes (took {time.time()-t0:.1f}s)")

print(f"  Writing metadata to: {meta_path.resolve()}")
t0 = time.time()
metadata = [{"candidate_id": r.get("candidate_id", ""), "preview": t[:400]} for r, t in zip(records, texts)]
save_metadata(metadata, meta_path)
print(f"  Metadata saved: {meta_path.stat().st_size} bytes (took {time.time()-t0:.1f}s)")

# ── Final verification ──
print(f"\n=== Final verification ===")
print(f"  Index:     {index_path.resolve()}")
print(f"    size={index_path.stat().st_size}  mtime={time.ctime(index_path.stat().st_mtime)}")
import faiss as _faiss
_idx = _faiss.read_index(str(index_path))
print(f"    ntotal={_idx.ntotal}")

print(f"  Metadata:  {meta_path.resolve()}")
print(f"    size={meta_path.stat().st_size}  mtime={time.ctime(meta_path.stat().st_mtime)}")
_meta = json.loads(meta_path.read_text(encoding="utf-8"))
print(f"    candidates={len(_meta)}")

if _idx.ntotal != len(records):
    print(f"\n  *** MISMATCH: index.ntotal={_idx.ntotal} but loaded {len(records)} records! ***")
    sys.exit(1)

if len(_meta) != len(records):
    print(f"\n  *** MISMATCH: metadata has {len(_meta)} entries but loaded {len(records)} records! ***")
    sys.exit(1)

print(f"\nDONE! Index built successfully with {len(records)} candidates.")

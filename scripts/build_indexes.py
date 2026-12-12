"""Build the retrieval indexes for every pipeline version in pipelines/.

Run:  .venv/bin/python scripts/build_indexes.py [v1 v2 ...]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kra.corpus import load_documents  # noqa: E402
from kra.retrieval.pipeline import load_pipeline  # noqa: E402

names = sys.argv[1:] or ["v1", "v2"]
docs = load_documents()
print(f"documents: {len(docs)}")
for name in names:
    t0 = time.time()
    p = load_pipeline(name)
    p.build(docs)
    print(f"{name}: {len(p.chunks)} chunks indexed in {time.time() - t0:.1f}s -> {p.index_dir}")

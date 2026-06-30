# segclr-trace

Staged evaluation of SegCLR embeddings as neurite fragment re-ID descriptors for gap bridging in connectomics proofreading.

## Phase 0 — free prototype, no training

**Question:** Do released SegCLR embeddings fingerprint a neurite endpoint well enough to retrieve its true continuation across a simulated sectioning gap, ranked above trajectory-gated distractors by cosine similarity alone?

**Notebook:** [`notebooks/phase0_reid_prototype.ipynb`](notebooks/phase0_reid_prototype.ipynb)

### Protocol

1. Select long, proofread neurites from MICrONS or H01.
2. Sever each neurite at a skeleton edge (ground truth known by construction).
3. Simulate gaps of 1, 2, 5, 10 sections.
4. Pull SegCLR embeddings at each cut endpoint.
5. Build a pool of K trajectory-gated distractor endpoints from nearby neurites.
6. Rank by cosine similarity to the proximal query embedding.
7. Record rank of true match. Stratify by gap size.

**Decision rule:** If top-1 accuracy at 2-section gap ≥ 2× chance (1/K), the released embedding has re-ID signal → proceed to Phase 1. Otherwise, a finer re-ID-trained descriptor is needed before the fingerprint idea is viable.

### Modes

| Mode | Data | Embeddings |
|------|------|-----------|
| `mock` | Synthetic straight neurites | Structured synthetic (no network needed) |
| `cave` | Real MICrONS / H01 skeletons | Real SegCLR via CAVE feature store |

### Quick start (mock mode)

```bash
pip install -r requirements.txt
jupyter notebook notebooks/phase0_reid_prototype.ipynb
```

### Quick start (real data)

Set in the notebook config cell:

```python
MODE = "cave"
DATASTACK = "minnie65_public"       # or "h01_c3_flat"
FEATURE_STORE_URL = "<ask maintainers>"
SECTION_THICKNESS_NM = 40.0        # MICrONS; use 33.0 for H01
```

## Structure

```
segclr_trace/
  embeddings.py   CAVE feature store access + mock embedding store
  skeleton.py     skeleton graph utilities, gap-cut simulation
  retrieval.py    cosine retrieval, trajectory gate, top-k metrics
  data.py         skeleton loading (CAVE or synthetic)
notebooks/
  phase0_reid_prototype.ipynb
```
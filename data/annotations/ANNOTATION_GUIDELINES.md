# MRZ Annotation Guidelines & Format Specification

## 1. Canonical Image Preparation (Before Annotation)

Based on the Phase 0 dataset audit:
- **EXIF Orientation:** 118 images carry non-default EXIF rotation tags. All images **must** be converted to canonical EXIF-transposed RGB (`.jpg`/`.png`) before annotation so pixel coordinates match across OpenCV, PIL, labeling tools, and ONNX inference.
- **Format Normalization:** Non-JPEG formats (`webp`, `avif`, `gif`, `.jpeg-detail`) must be decoded via Pillow and saved as canonical RGB images before labeling.
- **Exact Duplicates:** 167 exact duplicate files (144 groups, including 19 cross-folder groups) must be deduplicated before splitting so only one canonical file per SHA-256 is annotated.
- **Document Groups (`doc_group_id`):** Near-duplicate clusters (186 clusters covering 427 images, including 26 cross-folder clusters) share a `doc_group_id`. During splitting (`70% train / 15% val / 15% test`), **all images with the same `doc_group_id` must land in the same split** to prevent data leakage.

---

## 2. Canonical Storage Format

Annotations are stored as **JSON Lines** (`.jsonl`, one JSON object per image) validated against [schema.json](schema.json).

- **Single source of truth:** `data/annotations/annotations.jsonl`
- **Export targets (derived, never hand-edited):**
  - YOLO detection labels (`class cx cy w h` normalized, class `0 = mrz`) for Phase 2 detector training.
  - Rectified MRZ crops + line transcripts (`tsv`/`jsonl`) for Phase 4 recognizer training.

### Example Record (Positive TD3 Passport)

```json
{
  "schema_version": "1.0",
  "image_id": "img_00001",
  "rel_path": "IND_PASSPORT/example.jpg",
  "doc_group_id": "docgrp_00001",
  "width": 1200,
  "height": 850,
  "has_mrz": true,
  "mrz_format": "TD3",
  "annotations": [
    {
      "bbox_xyxy": [72.0, 650.0, 1134.0, 795.0],
      "quad_xy": [[76.0, 658.0], [1130.0, 650.0], [1134.0, 788.0], [72.0, 795.0]],
      "rotation_deg_approx": 0,
      "mrz_lines": [
        "P<INDDOE<<JANE<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "Z1234567<8IND9001015F3001012<<<<<<<<<<<<<<04"
      ],
      "legible": true,
      "occluded": false,
      "glare": false,
      "truncated": false
    }
  ],
  "quality_flags": [],
  "annotation_status": "verified_full",
  "notes": ""
}
```

### Example Record (Negative Sample — No MRZ)

```json
{
  "schema_version": "1.0",
  "image_id": "img_00512",
  "rel_path": "IND_AADHAAR/example.jpg",
  "doc_group_id": "docgrp_00490",
  "width": 1000,
  "height": 640,
  "has_mrz": false,
  "mrz_format": "none",
  "annotations": [],
  "quality_flags": [],
  "annotation_status": "verified_full",
  "notes": ""
}
```

---

## 3. Labeling Rules

1. **What counts as MRZ:**
   - Only ICAO 9303 Machine Readable Zones (`TD1`: 3 lines × 30 chars, `TD2`: 2 lines × 36 chars, `TD3`: 2 lines × 44 chars).
   - Do **not** label barcodes, PDF417 codes, serial numbers, or regular printed text as MRZ.
2. **Tight Geometry (`quad_xy` and `bbox_xyxy`):**
   - `quad_xy` must tightly wrap all MRZ lines (all 2 or 3 lines as a single MRZ block) with a small uniform margin (~2–5% of MRZ height) so characters are never clipped.
   - Always order `quad_xy` clockwise starting from the **top-left corner of line 1** in reading order (`TL -> TR -> BR -> BL`). This encodes orientation directly for Phase 3 perspective rectification.
   - `bbox_xyxy` is the tight axis-aligned bounding box enclosing `quad_xy`.
3. **Character Transcription (`mrz_lines`):**
   - Allowed alphabet: `A–Z` (uppercase), `0–9`, and `<` only.
   - Exact line lengths: TD1 = `30`, TD2 = `36`, TD3 = `44`.
   - Every fully transcribed record should be cross-checked with the Phase 1 ICAO 9303 parser/checksum validator. If a checksum fails, re-verify the image; if the source document itself is a mockup/redacted sample with invalid check digits, mark `"synthetic_or_mockup"` or `"redacted"` in `quality_flags` and record the exact visible characters in `mrz_lines`.
4. **Illegible / Partial / Occluded MRZ:**
   - If an MRZ is clearly present but unreadable due to blur, glare, or redaction, still annotate `quad_xy`/`bbox_xyxy` (useful for detector training) and set `"legible": false`, `"mrz_lines": null`.
5. **Negative Samples (`has_mrz: false`):**
   - Keep negative documents (Aadhaar, PAN, Driver's Licenses, Voter IDs, passport back pages without MRZ) in the dataset so the detector is explicitly trained and evaluated against false positives.

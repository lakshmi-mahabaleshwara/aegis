# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Manifests and skill wrappers pin against these releases, so behavior changes
that affect output are called out explicitly under **Changed**.

## [Unreleased]

### Added
- **`ocr.low_confidence_action`** (`review` in the packaged config, also
  the default when absent): what happens to text OCR reads below
  `ocr.confidence_threshold`. `review` keeps today's behaviour: the file
  goes to the not-processed folder for a person to check. `redact` blacks
  that text out on every frame like PHI and releases the file; report rows
  mark it `low_confidence_redacted`, it is counted in
  `low_confidence_redacted_count` (not `low_confidence_count`, which the
  runners hold files on), and the envelope's `needs_manual_review` stays
  false for it. Any other value is refused with a `ValueError`. Scanner
  labels OCR reads unreliably are blacked out too: on 60 synthetic lung
  ultrasound frames, `redact` released all 60 (27 held with `review`),
  removed all PHI, and blacked out 31 of 660 scanner-marker readings
  (mostly MI values). The benchmark that prompted it held 21 of 119 cine
  loops, none of them for PHI.
- **Cine loops are processed a frame at a time** (`runtime.stream_multiframe`,
  on in the packaged config). A multi-frame DICOM used to be decoded whole,
  so memory grew with the loop's length: a 2.6 GB loop (1,800 frames of
  600x800 RGB) peaked at 7.8 GB, 4.7 GB above a 10-frame loop. Now the
  loader reads only the header, OCR decodes only the keyframes, one pass
  over the frames finds the value range the header needs, and the output is
  written while each frame is decoded and redacted in turn: the same loop
  peaks at 3.2 GB, 0.2 GB above the 10-frame one, and longer loops stay
  there (the rest is the OCR and NER models). The files written are byte for byte the
  same (checked on uncompressed, Big Endian, implicit VR, RLE and JPEG
  loops, 8/12/16-bit, signed, RGB, YBR and planar colour, ultrasound
  regions, odd lengths, and elements after the pixel data). A file it
  cannot reproduce exactly (other dtypes or layouts, a deflated file, a
  nearly blank loop the scrub rescales) is loaded whole as before; so is
  every file when the setting is off or absent, or for a `LoadDicomRawd`
  built without a config. A frame that fails to decode while the output is
  written removes the partial file. The in-memory result's `image` for a
  streamed file is a `MultiFrameSource` (with `shape` and `meta`;
  `np.asarray` of it gives the redacted volume) instead of a tensor.
- **`runtime.max_decoded_pixel_mb`** (4096 in the packaged config; absent
  or 0 = no limit): a DICOM file, or a whole series, whose pixel data
  decodes to more than this is sent to the not-processed folder without
  being decoded, logged once as `NOT PROCESSED (TOO LARGE)` with its size
  and the setting, and counted as not processed rather than as an error.
  The size comes from the header, so a 54 MB JPEG loop that decodes to
  432 MB counts as 432 MB.

### Fixed
- **A time beside a date was left visible when OCR misread its spacing.**
  OCR often splits "08/01/2021 23:16" into two fragments, and the time was
  only redacted when it read exactly `HH:MM`: `23: 16`, `23 :16`, `23:1Z`,
  or `23.16` (which the clinical "standalone decimal" pattern keeps) stayed
  on screen. In the benchmark on 119 cine loops, 47% of burnt-in
  date/time boxes were left partly visible; a local reproduction with real
  OCR traced this to the time fragment. Line context now
  redacts a time-shaped fragment right beside a date (before or after it),
  tolerating OCR's spacing and look-alike characters, even where the
  clinical patterns would keep it alone. A time on its own, and values after
  a date (`MI 0.6`, `2.8MHz`), are not affected.
- **A time OCR split without its colon was still left visible beside a
  date.** The GPU benchmark on the 119 synthetic cine loops released 15
  files with 12-31% of the date/time still on screen: OCR had read
  "05/05/2021 19:20" as `05/05/2021 19` + `20`, "12/05/2020 22:04" as
  `12/05/2020` + `22` + `04`, and "05/07/2023 07:27" as `05/07 /2023` +
  `07 : 27`, and the rule above only recognised a whole `HH:MM`-shaped
  fragment beside a date written without spaces. Line context now also
  reads the line's fragments as one string and redacts every fragment
  covered by a date (spaces allowed around its separators) with a time
  right after or before it whose colon may be missing; the time must end,
  or start, at a fragment boundary. A bare hour with no minutes, a number
  running into a unit or a label (`20 cm`, `Gn 47`), and a lone number
  before a date are not affected. Re-run on all 119 loops with real OCR
  and NER, old and new rule on the same OCR output: date/time boxes fully
  removed rose from 86.6% to 100%, files with every PHI box removed from
  103 to 119, and no other box changed (every scanner marker is kept as
  before).
- **Middle initials were left visible after a redacted name.** Two causes:
  redaction padding stopped at the anti-aliased (grey) first column of the
  initial's letter, treating it as image content, so the initial OCR had
  dropped stayed on screen; and when OCR did read the initial, often wrongly
  ("6 ." for "G."), it was classified on its own and kept. Padding now
  crosses up to two such grey columns (a wider grey run is still image
  content and still stops it), and line context redacts a single-character
  initial or a name suffix (`Jr.`, `III`) right after a redacted name, even
  a letter on the clinical allowlist (`M`, `B`). On 60 synthetic frames,
  name boxes fully removed rose from 82% to 97% and frames with all PHI
  removed from 77% to 95%; every frame that would be released had all its
  PHI removed, scanner markers were untouched (99.7%, the same two as
  before) and no fan pixel changed.
- **Multi-frame files that shared a series were never de-identified.** In
  series mode, two cine loops with the same Series UID and image size, or
  a cine loop beside still images of the same size, were grouped into one
  series: the volume could not be built or redacted, and every file of the
  series went to the not-processed folder. Each multi-frame file is now
  processed as a single file, and the other files of its series form the
  series as before. The outputs stay linked: UIDs are remapped from the
  salt and the original UID, so the clips and stills keep one new Series
  UID and Study UID. Series of single-frame files are planned as before.
- **Series mode hung with `dataloader_num_workers` above 0.** pydicom
  keeps the file object a dataset was read from, and every DICOM is read
  through fsspec, whose local file object is closed after the read and
  cannot be pickled. Each worker's result therefore failed to reach the
  main process, which waited for it forever with no error (a traceback was
  only printed from a background thread). The loaders now read through a
  shared `read_dicom` helper that drops that reference; it is only needed
  for deferred reads, which Aegis never uses. With cloud storage (S3, GCS,
  Azure) there was no hang: their file objects pickle by reopening the
  remote object, so every copy of a dataset (the header scrub's working
  copy, each worker hand-off) opened it again and left it open. That stops
  too. Output is unchanged: a 2-worker run over the test corpus matches a
  0-worker run byte for byte. The default (0 workers) was never affected.
  Present since cloud storage support was added (0.1.0).
- **Big Endian DICOMs could not be de-identified.** Every file in the
  retired Explicit VR Big Endian transfer syntax (still found in old
  archives) failed at the save step and went to the not-processed folder:
  each output is written as Explicit VR Little Endian, and pydicom's
  `save_as` refuses to change the byte order. Had it saved, the 16-bit
  pixels would also have been byte-swapped (3402 became 18957), as the
  scrub stored pydicom's big-endian array as it was. `inject_pixel_data`
  now stores little-endian pixels and byte-swaps the file's other binary
  values (OW, OF, OL, OD, OV; it refuses a UN value, whose layout is
  unknown), and the savers write with `pydicom.dcmwrite`, which re-encodes
  the numbers. Present since the first release; no PHI was exposed, since
  these files were never written.
- **Burnt-in PHI was not redacted in multi-frame DICOMs (cine loops).**
  A multi-frame file is its own one-file series, so it runs through the
  single-file pipeline, whose loader (`LoadDicomRaw`) only reshaped 2D and
  single-frame RGB arrays. RGB cine loops `(frames, H, W, 3)` were then
  read with the wrong axes: keyframe OCR scanned image rows instead of
  frames, never saw the overlay text, and the file was written with 0
  pixels changed, not sent to review, and still stamped as pixel-redacted.
  Grayscale cine loops crashed EasyOCR and went to review. The loader now
  converts both to `(C, frames, H, W)` volumes using `SamplesPerPixel`
  (as pydicom does), the header-scrub step writes them back as
  multi-frame, and any other layout fails closed. `RedactPixelPHI` also
  rejects a 4-D array whose channel axis is not 1 or 3, so a mis-shaped
  volume is quarantined instead of passed through. Affects the runners
  (both modes), `aegis-deidentify` and the MCP server.
- **Partial names and times were left visible.** OCR returns a text line
  as separate word groups ("Robinson," / "Brandy S.", "08/01/2021" /
  "23:16"), and each was classified alone, without the context that makes
  it PHI, so a first name or a time beside a redacted surname or date was
  kept. Fragments on the same line are now also classified together
  (`ner.line_context`, default on): PHI spans are located in the joined
  line and every fragment they cover is redacted. It only adds redaction;
  fragments matching the clinical allowlist/patterns stay kept, and
  separate columns (e.g. scanner settings) are not joined. OCR also drops
  very short tokens next to longer ones (the "S." in "Brandy S."), so a
  redaction box now also grows sideways over adjacent pixels of its own
  text colour — up to `ocr.redaction_padding` text heights (default 1.5),
  stopping at a gap wider than a word space and never into kept text.
  Background and image content beside the text (e.g. an ultrasound fan)
  are not touched. The pixel report still records the OCR box.
- **Low-confidence text in a multi-file series no longer slips through.**
  Single files and single images with low-confidence OCR regions went to
  review, but multi-file DICOM series and image folders were released
  regardless. They now follow the same rule: the whole series/folder is
  copied to the review folder, and any output already written for it is
  removed. The series summary log now reports `Not processed`.
- **Burnt-in names were not redacted under transformers 5.** transformers 5
  loads the pinned Stanford NER model's (uncased) tokenizer with
  `do_lower_case=False`, so every capitalized word became `[UNK]` and the
  model stopped detecting patient names, doctors and hospitals; only dates
  and the regex heuristics still fired. transformers is now held to
  `>=4.57.0,<4.58` (pyproject, requirements.txt, Docker constraints), and a
  regression test checks the tokenizer keeps capitalized names.
- **NER label mismatch.** `ner.phi_labels` listed labels the model never
  emits (`DOCTOR`, `IDNUM`, …) while omitting ones it does (`HCW` for
  doctors/staff, `ID` for identifiers), so NER-detected doctors and IDs were
  kept. The list now matches the model (`PATIENT`, `HCW`, `HOSPITAL`, `ID`,
  `DATE`, `PHONE`; `VENDOR` deliberately excluded), and the classifier checks
  it against the loaded model at startup — warning on dead labels and failing
  closed (treating text as PHI) when nothing overlaps.
- **Memory use on long cine loops roughly halved.** Each file's arrays
  stayed in memory while the next file was processed (a `for` loop keeps
  its previous item until the next one is ready), so two large cine loops
  in a row held both at once: about 3 GB left over from a 366 MB, 466-frame
  loop when the next one started. On a 12.7 GB Colab runtime, which has no
  memory compression or swap, this could kill the kernel partway through
  a run. The runners now free each item once the next one is requested,
  and `api.deidentify` frees the previous result before loading the next
  file. Pixel redaction also stopped making extra full-volume copies: a
  second copy on return from volume redaction, a duplicate of the original
  in the ultrasound-mask path, a full-size temporary when restoring the
  diagnostic region, and a copy of the redaction mask. Peak memory for two
  large cine loops back to back fell from 7.4 GB to 5.0 GB. Output is
  byte-identical.
- **A single large cine loop could still run out of memory.** An 857 MB
  RGB loop (1,090 frames) was 3.3 GB as float32, and the single-file
  pipeline held up to three such copies at once: 10.9 GB at the peak,
  which killed a 12.7 GB Colab runtime. The DICOM loaders now keep pixels
  in their stored dtype (see **Changed**) and take pydicom's decoded array
  without copying it. Redaction zeros the PHI mask in the loader's own
  volume instead of a copy (`RedactPixelPHId(inplace=True)`, set by the
  pipeline builders; the default still copies), and with an ultrasound
  mask OCR blanks the diagnostic region on each keyframe's copy instead
  of on a copy of the whole volume. The header scrub no longer decodes
  the pixels it just wrote back into another volume, and frees pydicom's
  cached copy of the source pixels before `deepcopy` would copy it. Peak
  memory for that file fell from 10.9 GB to 5.4 GB (Linux), and
  redaction got faster (25 s vs 54 s on CPU). Output files and
  reports are byte-identical.
- **Ground-truth reports are crash-safe.** Report rows now stream to disk per
  file instead of being written once at the end, so an interrupted run keeps
  the rows of every completed file. Applies to the DICOM and image runners,
  `api.deidentify`, and MCP batch jobs.

### Changed
- Pixel redaction output changes as a result of the two fixes above:
  more of the date/time line and of the name line (initials, suffixes) is
  redacted. Nothing that was redacted before is kept now.
- **The redaction mask of a volume is one `(H, W)` frame**
  (`image_redaction_mask` for multi-frame files and series): 1 where
  redaction changed the pixel on at least one frame. It used to have the
  volume's full `(C, D, H, W)` shape, one byte per sample per frame (as
  large as an 8-bit cine loop itself), while every frame is redacted in the
  same place. Code reading it per frame must drop the frame axis. Nothing in
  the package reads it; output files and reports are unchanged.
- **DICOM single-file mode now follows `runtime.dataloader_num_workers`**,
  as series mode and both image modes already did; it used to run in
  process whatever the setting. The default stays 0. Each worker loads its
  own OCR and NER models (about 1 GB) and works on its own file, and up to
  two finished results per worker wait to be collected, so memory grows
  with every worker; keep 0 for long cine loops.
- **Ages in burnt-in text are now redacted** via new `ner.age_patterns`
  (`Age 57Y`, `57 y/o`, `F 57Y`, DICOM `006M`, `M/57`, …). The model has no
  AGE label, so ages were previously always kept. Age patterns run before the
  clinical rules, which would otherwise preserve sex+age overlays such as
  `F 57Y` as an ultrasound frequency setting.
- Pixel redaction output changes as a result of the three items above: more
  regions (names, doctors, hospitals, IDs, ages) are redacted.
- Multi-frame DICOMs now get real OCR, so they take longer and redact
  more: up to 25 actual frames per file go through OCR + NER (about 20 s
  per cine loop on CPU, vs. ~2 s when the frames were misread), and
  burnt-in PHI is removed from every frame. Grayscale cine loops that used
  to land in the review queue with an OCR error are now processed.
- The vendor string written by `notebooks/synthetic_phi_generation.ipynb`
  (`SYNTHETIC-DEID-TUTORIAL`) is no longer redacted from burnt-in text. NER
  tagged its all-caps words as a person (`HCW`); a fully anchored
  `ner.clinical_patterns` entry now keeps exactly that string, including
  the shortened forms OCR produces (`SYNTHETIC-DEID - TUTO`).
- **DICOM pixels stay in their stored dtype in memory.** `LoadDicomRaw`
  and `LoadDicomSeries` return `uint8` for 8-bit data and
  `uint16`/`int16` for 16-bit data instead of float32 (4× and 2× less
  memory), and `ScrubDicomMetadatad` returns the scrubbed pixels in the
  input's dtype (float32 input still gives float32). Nothing needed
  floats: OCR gets its own normalized 8-bit copy of each keyframe,
  redaction writes zeros, and output is written in the stored dtype.
  `RedactPixelPHI` now gives OCR the same min-max-normalized image for
  integer input as for float input, so OCR sees exactly what it did when
  the loaders produced float32; a caller passing `uint8` arrays directly
  used to have them OCR'd unnormalized. With torch older than 2.3, which
  has no `uint16`, 16-bit unsigned data is still held as float32.
  Image (JPEG/PNG) loaders are unchanged.
- **NER is batched per image on a GPU.** When the NER model runs on a GPU
  (`ner.device: cuda` or `mps`), the texts of an image now go to the model
  together instead of in one call per OCR fragment: one call for the
  fragments and one for all split lines (`ner.gpu_batch_size`, default 32
  texts per batch). On CPU every text keeps its own call. Redaction output
  is unchanged: entities and decisions match per-text calls. If a batched
  call fails, its texts are retried one at a time, so an error still only
  fails closed on the text that caused it. `ner.gpu_batch_size: 0` restores
  one call per text on a GPU. transformers still prints its "pipelines
  sequentially on GPU" hint once, because Aegis calls the model per image.

## [0.2.0] - 2026-07-24

### Added
- **Agent-skill surface.** A single-invocation entry point,
  `monai_aegis.api.deidentify(input, output_dir, ...)`, and the
  `aegis-deidentify` console command. One input, one output directory, one
  PHI-free JSON envelope on stdout; behavior stays config-driven.
- **Result envelope contract.** `monai_aegis.envelope` builds a versioned,
  PHI-free run summary validated by the packaged
  `monai_aegis/schemas/envelope.schema.json`, shared by the CLI, the MCP
  server, and any wrapper.
- **Declarative verification.** `monai_aegis.verify` and the `aegis-verify`
  command run an independent second pass over de-identified output, driven
  by a YAML checklist (`monai_aegis/checklists/ps315.yaml` by default) and
  reporting against `monai_aegis/schemas/verification.schema.json`.
  Verification depends only on pydicom + PyYAML. Includes an
  `instance_uids_remapped` check that flags any patient-linkable UID left
  under an original institutional root, closing the loop on the UID-graph
  remap below.
- **Synthetic fixtures.** `monai_aegis.fixtures` and the `aegis-fixture`
  command generate deterministic fake DICOM/PNG/JPEG inputs (burnt-in text
  plus fake header identifiers) for exercising the pipeline without real
  data.
- **Skill config overlay.** `monai_aegis/config/config.skill.yaml`, applied
  by default on the skill surface, pins the behaviors a harness relies on
  (flat caller-owned output, deterministic ordering, ground-truth reports).
- **Packaging extras.** `pip install 'monai-aegis[cloud]'` (S3/GCS/Azure
  fsspec backends) and `'monai-aegis[mcp]'` (the aegis-mcp server).
- **`aegis-mcp` console command.** The MCP server now ships inside the
  package (`monai_aegis.mcp_server`) and is runnable as `aegis-mcp`.

### Changed
- **Deterministic DICOM UID regeneration.** Regenerated SOP Instance UIDs
  are now derived from `(tokenization salt, original UID)` instead of being
  random, so identical input + config + `AEGIS_TOKEN_SALT` reproduce
  byte-identical output. The single-file path, which previously left the
  source SOP Instance UID unchanged, now regenerates it like the series
  path, and `file_meta.MediaStorageSOPInstanceUID` is kept in sync with the
  dataset UID. Downstream consumers that joined on an output file's UID from
  a prior release will see different (now stable) values; the ground-truth
  CSVs are unaffected — they always keyed on the original UID.
- **Full UID-graph remap (PS3.15 action U).** Scrubbing now replaces *every*
  patient-linkable UID — Study, Series, FrameOfReference, and any referenced
  instance UID in nested sequences — not just SOP Instance UID. Previously
  these passed through verbatim, leaving the original institution-issued
  identifiers in the output and re-linkable to the source study. The remap is
  deterministic and consistent: a UID reused across the object (e.g. a
  ReferencedSOPInstanceUID) is rewritten to the same value everywhere, so
  cross-references survive; slices sharing a Study/Series UID receive the same
  replacement. Class- and implementation-identifying UIDs (SOP Class,
  Transfer Syntax, Implementation Class) and anything under the DICOM standard
  root are preserved so the object stays valid. Each remap is recorded in the
  ground-truth tag report as an `action=REMAP` row.
- The MCP server's result summarization now delegates to the shared
  `monai_aegis.envelope` implementation. Tool response shapes are unchanged.
- Behavioral dependencies now carry upper version bounds (pydicom `<4`,
  monai `<2`, easyocr `<2`, transformers `<6`). Minimum supported Python is
  now 3.10.
- **Repository restructure.** Sources moved to a `src/monai_aegis/` layout
  with `pyproject.toml` at the repo root (subpackages are now auto-discovered
  via `packages.find`). Docker files moved to `docker/`, the demo notebook to
  `notebooks/`. Import paths (`monai_aegis.*`) and console commands are
  unchanged. The pipeline runners' `--config` default now resolves the
  packaged `config.yaml` from the package location, so it works from any
  working directory.
- The MCP server implementation now lives in the package
  (`monai_aegis.mcp_server`, runnable as `aegis-mcp`); the root
  `aegis_mcp_server.py` remains as a thin backward-compatible launcher.

### Removed
- Stale `monai_aegis/setup.py`, which had drifted from `pyproject.toml`
  (missing packages and console scripts). `pyproject.toml` is the single
  packaging source of truth.

## [0.1.0]

### Added
- DICOM and image de-identification pipelines: PS3.15 metadata scrubbing
  with deterministic tokenization, OCR + Stanford NER burnt-in PHI
  redaction, series-aware volume processing, US fan-geometry scoped OCR.
- Ground-truth reporting (`aegis_pixel_detections.csv`,
  `aegis_tag_actions.csv`) and PS3.15 attestation stamping.
- fsspec-backed storage (local/S3/GCS/Azure), offline/air-gapped model
  resolution, and the `aegis-pipeline` unified CLI.
- `aegis-mcp` server exposing the pipeline as Model Context Protocol tools.

[0.2.0]: https://github.com/lakshmi-mahabaleshwara/aegis/releases/tag/v0.2.0
[0.1.0]: https://github.com/lakshmi-mahabaleshwara/aegis/releases/tag/v0.1.0

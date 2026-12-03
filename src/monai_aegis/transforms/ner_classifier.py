"""
MONAI Aegis NER Classifier — PHIClassifier

Semantic PHI detection using Stanford's de-identification NER model,
enhanced with heuristic pre-filters for short OCR fragments.

The classifier operates in two layers:
  1. **Heuristic pre-filter** — catches obvious PHI patterns that the NER model
     may miss on short, context-free OCR fragments (hospital names, date-ID
     combos, institution keywords).
  2. **Stanford NER model** — semantic classification for remaining text using
     the stanford-deidentifier-base transformer model.

All classification rules (PHI labels, clinical allowlist, clinical patterns,
PHI heuristic patterns) are loaded from config.yaml under the ``ner`` section.

Thread-safe: uses threading.local() for per-thread model instances.
"""
import os
import re
import threading
import logging
from typing import List, Dict, Any, Optional

from monai_aegis.config.config_loader import as_bool
from monai_aegis.transforms.utility import AegisIdentityManager

logger = logging.getLogger(__name__)

# A time and a middle initial are PHI because of what they stand next to, not on
# their own: "23:16" is the time of the date before it, "S." the initial of the
# name before it. OCR often reads both imperfectly ("23: 16", "23 :16", "23.16",
# "23:1Z", "6 ." for "G."), so the shapes allow spacing and look-alike characters.
_DIGIT = r'[0-9OoIlSZ]'                    # a digit, or a letter OCR mistakes for one
_DATE = r'(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})'
_DATE_AT_END = re.compile(rf'(?:^|\s){_DATE}\s*$')
_TIME_ONLY = re.compile(
    rf'^(?=.*\d)\s*{_DIGIT}{{1,2}}\s*[:;.,\s]\s*{_DIGIT}{{2}}(?:\s*[:;.]\s*{_DIGIT}{{2}})?'
    r'\s*(?:[AaPp]\.?\s*[Mm]\.?)?\s*$')
# OCR also splits a date and time anywhere, often dropping the colon:
# "05/05/2021 19" + "20", "12/05/2020" + "22" + "04", "05/07 /2023" + "07 : 27".
# So the line's fragments are joined by newlines and searched as one string:
# a date (spaces allowed around its separators) with a time right after or
# right before it (the colon may be missing). The time must end, or start,
# at a fragment boundary, so a value merely beginning with digits is not a time.
_DATE_SPACED = (r'(?:\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2,4}'
                r'|\d{4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2})')
_TIME_SPLIT = (rf'{_DIGIT}{{1,2}}\s*[:;.,]?\s*{_DIGIT}{{2}}(?:\s*[:;.]\s*{_DIGIT}{{2}})?'
               r'(?:\s*[AaPp]\.?\s*[Mm]\.?)?')
_DATE_THEN_TIME = re.compile(rf'(?<!\S)(?P<date>{_DATE_SPACED})\s+(?P<time>{_TIME_SPLIT})[ \t]*(?=\n|$)')
_TIME_THEN_DATE = re.compile(rf'(?:^|(?<=\n))[ \t]*(?P<time>{_TIME_SPLIT})\s+(?P<date>{_DATE_SPACED})(?!\S)')
_INITIAL_ONLY = re.compile(r'^\s*(?:[A-Za-z0-9]\s*\.?|(?i:jr|sr|ii|iii|iv)\.?)\s*$')
_HAS_LETTER = re.compile(r'[A-Za-z]')


def _date_time_fragments(fragments: List[str]) -> List[int]:
    """Indices of the fragments a date and its time cover, the line read as one string."""
    text, spans = '', []
    for fragment in fragments:
        if spans:
            text += '\n'
        spans.append((len(text), len(text) + len(fragment)))
        text += fragment
    hits = set()
    for pattern in (_DATE_THEN_TIME, _TIME_THEN_DATE):
        for m in pattern.finditer(text):
            if not re.search(r'\d', m['time']):      # look-alike letters only ("lO SS"), not a time
                continue
            start, end = min(m.start('date'), m.start('time')), max(m.end('date'), m.end('time'))
            hits.update(i for i, (s, e) in enumerate(spans) if s < end and e > start)
    return sorted(hits)


def flag_neighbours(fragments: List[str], flags: List[bool]) -> List[bool]:
    """Extend PHI flags along one OCR line to the pieces that belong to a neighbour.

    - A **time right after a date**, or right before one ("08/01/2021" +
      "23: 16"), however OCR spaced, misread or split it: the colon may be
      missing and the hour and minutes may be separate pieces, or the hour
      may sit in the date's piece ("05/05/2021 19" + "20"). Every piece the
      date and time cover is flagged, the date's too. This holds even for a
      piece the clinical patterns keep on its own ("23.16" looks like a
      decimal).
    - A **middle initial or name suffix** ("S.", "6 ." for a misread "G.",
      "Jr.") right after a flagged piece that holds letters and is not a date
      or a time, i.e. after a name. This holds even for a single letter on the
      clinical allowlist ("M", "B").

    Only ever adds flags.

    Args:
        fragments: The OCR text of one line's pieces, left to right.
        flags: The PHI flag of each piece so far.

    Returns:
        The flags, with these neighbours added.
    """
    out = list(flags)
    for i in _date_time_fragments(fragments):
        out[i] = True
    for i in range(1, len(fragments)):
        prev, cur = fragments[i - 1], fragments[i]
        if (out[i - 1] and _INITIAL_ONLY.match(cur) and _HAS_LETTER.search(prev)
                and not _DATE_AT_END.search(prev) and not _TIME_ONLY.match(prev)):
            out[i] = True
    return out


class PHIClassifier:
    """
    Thread-safe NER-based PHI classifier with configurable heuristic pre-filters.

    All classification rules are loaded from ``config['ner']``:
      - ``phi_labels`` — NER entity types treated as PHI (checked against the
        loaded model's label set at startup)
      - ``age_patterns`` — regex patterns for ages (the model has no AGE label)
      - ``clinical_allowlist`` — known terms that should never be redacted
      - ``clinical_patterns`` — regex patterns for clinical/technical text
      - ``phi_heuristic_patterns`` — regex patterns that indicate PHI

    Classification pipeline:
      0. Check **age patterns** — "57Y", "Age: 57", "F 57Y" → PHI. Runs before
         the clinical layers, whose ultrasound-frequency and probe-ID patterns
         would otherwise claim sex+age overlays like "F 57Y" / "F57Y".
      1. Check **clinical allowlist** — known device/parameter terms → NOT PHI
      2. Check **clinical patterns** — regex for ultrasound parameters → NOT PHI
      3. Check **PHI heuristic patterns** — date-IDs, institution names → PHI
      4. **Stanford NER model** — semantic classification for remaining text

    Thread-safe: uses ``threading.local()`` per-thread model instances.

    Args:
        config: Configuration dict with 'ner' section.

    Example::

        classifier = PHIClassifier(config=config)
        results = classifier.classify_texts(["SKANDA DIAGNOSTIC CENTRE", "D 13.0"])
        # results = [True, False]
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._thread_local = threading.local()
        ner_config = config.get('ner', {})
        self.model_name = ner_config.get('model_name', 'StanfordAIMI/stanford-deidentifier-base')
        # Exact model-repo commit from config.yaml (ner.model_revision) —
        # pinned there so the model cannot silently change under a
        # deployment. None/empty floats on the repo's default branch.
        self.model_revision = ner_config.get('model_revision') or None
        # Air-gapped mode: resolve the model from the local HF cache only —
        # no network calls, even for revision/update checks.
        self.local_files_only = as_bool(ner_config.get('local_files_only'), default=False)
        self.device = ner_config.get('device', 'cpu')
        # GPU only: NER texts of one image go to the model in batches of this
        # size instead of one call per text. On CPU every text keeps its own
        # call. 0 (or 1) = one call per text on every device.
        self.gpu_batch_size = int(ner_config.get('gpu_batch_size', 32) or 0)

        # Load all classification rules from config
        self.phi_labels = set(ner_config.get('phi_labels', []))
        self.clinical_allowlist = set(
            s.lower() for s in ner_config.get('clinical_allowlist', [])
        )
        self.clinical_patterns = [
            re.compile(p) for p in ner_config.get('clinical_patterns', [])
        ]
        self.phi_heuristic_patterns = [
            re.compile(p) for p in ner_config.get('phi_heuristic_patterns', [])
        ]
        self.age_patterns = [
            re.compile(p) for p in ner_config.get('age_patterns', [])
        ]
        # OCR fragments are the burned-in PHI this pipeline exists to redact,
        # so they are never logged raw. This tokenizer renders them as the
        # same deterministic token the ground-truth report uses, keeping log
        # lines correlatable with the report without disclosing content.
        self._identity = AegisIdentityManager.from_config(config)

    def _safe(self, text: str) -> str:
        """PHI-safe descriptor of an OCR fragment for logging (token + length)."""
        return f"{self._identity.get_token(text)} len={len(text)}"

    @property
    def pipeline(self):
        """Lazily create a per-thread NER pipeline.

        Raises ``ValueError`` (cached, so the model is not reloaded on every
        call) when ``phi_labels`` shares no label with the loaded model —
        callers treat NER errors as PHI, so such a misconfiguration fails
        closed instead of silently preserving every name.
        """
        label_error = getattr(self._thread_local, 'label_error', None)
        if label_error is not None:
            raise label_error
        if not hasattr(self._thread_local, 'pipeline'):
            if self.local_files_only:
                # HF honours these process-wide flags across tokenizer,
                # config, and model loading — the only reliable way to
                # guarantee zero network traffic in air-gapped deployments.
                os.environ.setdefault('HF_HUB_OFFLINE', '1')
                os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
            from transformers import pipeline as hf_pipeline
            logger.info(
                "Loading NER model '%s' (revision: %s, offline: %s) on device '%s' (thread: %s)",
                self.model_name, self.model_revision or 'default',
                self.local_files_only, self.device,
                threading.current_thread().name,
            )
            # Offline resolution is driven by the HF_HUB_OFFLINE /
            # TRANSFORMERS_OFFLINE env vars set above (honoured across the
            # tokenizer, config, and model loads). We deliberately do NOT
            # pass local_files_only through model_kwargs: transformers >= 5
            # forwards its own local_files_only into AutoConfig.from_pretrained,
            # so a duplicate here raises "got multiple values for keyword
            # argument 'local_files_only'" and breaks NER entirely.
            pipe = hf_pipeline(
                'token-classification',
                model=self.model_name,
                revision=self.model_revision,
                device=self.device,
                aggregation_strategy='simple',
            )
            try:
                self.check_phi_labels(pipe)
            except ValueError as exc:
                self._thread_local.label_error = exc
                raise
            self._thread_local.pipeline = pipe
        return self._thread_local.pipeline

    def check_phi_labels(self, pipe: Any) -> None:
        """Compare ``phi_labels`` with the entity labels the loaded model emits.

        A PHI label the model emits but the config omits is silently kept
        visible (e.g. the Stanford model tags doctors ``HCW`` and identifiers
        ``ID``; a config listing ``DOCTOR``/``IDNUM`` never redacts them), so
        mismatches are surfaced here rather than discovered in the output:

        - no overlap at all → ``ValueError`` (NER could never flag anything);
        - configured labels the model never emits → warning (dead config);
        - model labels not configured → info (deliberately non-PHI, e.g. VENDOR).

        Models that expose no ``config.id2label`` mapping are not checked.
        """
        id2label = getattr(getattr(getattr(pipe, 'model', None), 'config', None), 'id2label', None)
        if not isinstance(id2label, dict):
            return
        model_labels = {re.sub(r'^[BI]-', '', str(label)) for label in id2label.values()} - {'O'}
        if not model_labels:
            return
        if not (self.phi_labels & model_labels):
            message = (
                f"ner.phi_labels {sorted(self.phi_labels)} shares no label with NER model "
                f"'{self.model_name}', which emits {sorted(model_labels)} — NER could never "
                f"flag PHI. Update ner.phi_labels to this model's labels."
            )
            logger.error(message)
            raise ValueError(message)
        unknown = sorted(self.phi_labels - model_labels)
        if unknown:
            logger.warning(
                "ner.phi_labels lists labels the NER model never emits (no effect): %s. "
                "Model labels: %s", unknown, sorted(model_labels),
            )
        not_phi = sorted(model_labels - self.phi_labels)
        if not_phi:
            logger.info("NER labels treated as non-PHI (not in ner.phi_labels): %s", not_phi)

    def _batches_on(self, pipe: Any) -> bool:
        """True when NER should batch: the loaded model runs on a GPU and
        ``ner.gpu_batch_size`` is above 1.

        Decided from the device the model actually loaded on, not the config
        string. On CPU the forward pass is compute-bound, so batching saves
        little and padding adds work: each text keeps its own call there.
        """
        device_type = getattr(getattr(pipe, 'device', None), 'type', None)
        return self.gpu_batch_size > 1 and isinstance(device_type, str) and device_type != 'cpu'

    def _run_ner(self, texts: List[str]) -> List[Any]:
        """NER entities for each text, or the exception that text raised.

        On a GPU the texts go to the model in batches of ``ner.gpu_batch_size``
        (one call for all the texts of an image, instead of one per text). If a
        batched call fails, its texts are retried one at a time, so an error
        only affects the text that caused it, as with per-text calls. Callers
        treat an exception as PHI (fail closed).
        """
        if not texts:
            return []
        try:
            pipe = self.pipeline
        except Exception as exc:
            return [exc] * len(texts)
        if len(texts) > 1 and self._batches_on(pipe):
            try:
                out = pipe(list(texts), batch_size=self.gpu_batch_size)
                if not isinstance(out, list) or len(out) != len(texts):
                    raise ValueError(f"batched NER returned {type(out).__name__}, not {len(texts)} results")
                return out
            except Exception as exc:
                logger.warning("Batched NER failed (%s); retrying %d texts one at a time",
                               type(exc).__name__, len(texts))
        results = []
        for text in texts:
            try:
                results.append(pipe(text))
            except Exception as exc:
                results.append(exc)
        return results

    def _is_age(self, text: str) -> bool:
        """Check if text matches an age pattern (redacted ahead of clinical rules)."""
        return any(p.search(text) for p in self.age_patterns)

    def _is_clinical(self, text: str) -> bool:
        """Check if text matches known clinical/technical terms."""
        normalized = text.strip().lower()
        if normalized in self.clinical_allowlist:
            return True
        return any(p.search(text) for p in self.clinical_patterns)

    def _is_phi_heuristic(self, text: str) -> bool:
        """Check if text matches heuristic PHI patterns."""
        return any(p.search(text) for p in self.phi_heuristic_patterns)

    def classify_line(self, fragments: List[str]) -> List[bool]:
        """Classify the OCR fragments of one text line *in context*.

        OCR splits a line into word groups, and a fragment judged alone
        loses the context that makes it PHI: in "Robinson, Brandy S." the
        surname is caught but "Brandy S." alone is not; in
        "08/01/2021 23:16" the date is caught but "23:16" alone is not.

        The fragments are joined back into their line (single spaces) and
        PHI *spans* are located in it — age patterns, PHI heuristic
        patterns, and PHI-labelled NER entities with their character
        offsets. A fragment is flagged when it overlaps a span, so a name
        on the line pulls in only the fragments it covers, not the whole
        line. A fragment the clinical layer preserves on its own is never
        flagged by context. On an NER error every other fragment is
        flagged (fail closed, as in :meth:`classify_texts`).

        Callers OR the result with the per-fragment flags from
        :meth:`classify_texts`: line context only ever adds redaction.

        Args:
            fragments: The fragments of one line, left to right.

        Returns:
            One flag per fragment — True if line context marks it as PHI.
        """
        return self.classify_lines([fragments])[0]

    def classify_lines(self, lines: List[List[str]]) -> List[List[bool]]:
        """:meth:`classify_line` for several lines, e.g. every split line of
        one image. On a GPU their NER runs as one batched call; on CPU each
        line has its own call. Results are the same either way.

        Args:
            lines: Each line's fragments, left to right.

        Returns:
            One list of flags per line, one flag per fragment.
        """
        prepared = []                  # per line: None, or (offsets, line, protected, prefix, spans)
        ner_texts, ner_lines = [], []  # NER input text, and the index of the line it belongs to
        for li, fragments in enumerate(lines):
            parts = [f.strip() for f in fragments]
            offsets, pos = [], 0
            for part in parts:
                offsets.append((pos, pos + len(part)))
                pos += len(part) + 1
            line = " ".join(parts)
            protected = [not part or self._is_clinical(part) for part in parts]
            if not line.strip() or all(protected):
                prepared.append(None)
                continue

            spans = []
            for pattern in self.age_patterns + self.phi_heuristic_patterns:
                spans.extend(m.span() for m in pattern.finditer(line))

            # Same short-text context wrapping as classify_texts.
            prefix = "The report mentions " if len(line.split()) <= 3 else ""
            prepared.append((offsets, line, protected, prefix, spans))
            ner_texts.append(f"{prefix}{line}." if prefix else line)
            ner_lines.append(li)

        entities_by_line = dict(zip(ner_lines, self._run_ner(ner_texts)))
        results = []
        for li, prep in enumerate(prepared):
            if prep is None:
                results.append([False] * len(lines[li]))
                continue
            offsets, line, protected, prefix, spans = prep
            try:
                entities = entities_by_line[li]
                if isinstance(entities, Exception):
                    raise entities
                for ent in entities:
                    label = ent['entity_group'].replace('B-', '').replace('I-', '')
                    if label not in self.phi_labels:
                        continue
                    start, end = ent.get('start'), ent.get('end')
                    if start is None or end is None:
                        spans.append((0, len(line)))       # no offsets: whole line
                    else:
                        spans.append((start - len(prefix), end - len(prefix)))
            except Exception as e:
                logger.error("NER line classification error for %s: %s",
                             self._safe(line), type(e).__name__)
                spans.append((0, len(line)))

            results.append([
                not prot and any(s < b and a < e for s, e in spans)
                for (a, b), prot in zip(offsets, protected)
            ])
        return results

    def classify_texts(self, texts: List[str]) -> List[bool]:
        """
        Classify a list of text strings as PHI or non-PHI.

        Classification order:
          1. Empty/whitespace → NOT PHI
          2. Age patterns → PHI (before the clinical rules — see class docs)
          3. Clinical allowlist/patterns → NOT PHI
          4. PHI heuristic patterns → PHI
          5. NER model → PHI if any PHI entity detected

        Args:
            texts: List of OCR-detected text strings.

        Returns:
            List of booleans — True if the text contains PHI, False otherwise.
        """
        results = []
        texts_for_ner = []  # (index, text) pairs needing NER
        
        for i, text in enumerate(texts):
            text = text.strip()
            if not text:
                results.append(False)
                continue

            # Layer 0: Ages → redact. Must precede the clinical layer: "F 57Y"
            # would otherwise match the ultrasound-frequency pattern.
            if self._is_age(text):
                logger.debug("Age (redacted): %s", self._safe(text))
                results.append(True)
                continue

            # Layer 1: Clinical allowlist/patterns → preserve
            if self._is_clinical(text):
                logger.debug("Clinical term (preserved): %s", self._safe(text))
                results.append(False)
                continue

            # Layer 2: PHI heuristic patterns → redact
            if self._is_phi_heuristic(text):
                logger.debug("Heuristic PHI (redacted): %s", self._safe(text))
                results.append(True)
                continue

            # Layer 3: Defer to NER model
            results.append(None)  # placeholder
            texts_for_ner.append((i, text))

        # NER for the remaining texts: one batched call on a GPU, one call
        # per text on CPU (see _run_ner).
        if texts_for_ner:
            ner_texts = [t for _, t in texts_for_ner]
            # Wrap short fragments in context to help the NER model
            contextualized = [
                f"The report mentions {t}." if len(t.split()) <= 3 else t
                for t in ner_texts
            ]

            for (idx, orig_text), entities in zip(texts_for_ner, self._run_ner(contextualized)):
                try:
                    if isinstance(entities, Exception):
                        raise entities
                    is_phi = any(
                        ent['entity_group'].replace('B-', '').replace('I-', '') in self.phi_labels
                        for ent in entities
                    )
                    if is_phi:
                        # entity_group values are category labels (PATIENT,
                        # DATE, ...), never the matched text — safe to log.
                        logger.debug("NER classified as PHI: %s → %s", self._safe(orig_text),
                                     [e['entity_group'] for e in entities])
                    else:
                        logger.debug("NER classified as non-PHI (preserved): %s", self._safe(orig_text))
                    results[idx] = is_phi
                except Exception as e:
                    logger.error("NER classification error for %s: %s", self._safe(orig_text),
                                 type(e).__name__)
                    results[idx] = True  # default to PHI for safety

        return results

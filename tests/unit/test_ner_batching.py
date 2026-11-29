"""NER batching: one call per text on CPU, one batched call per image on a GPU.

On a GPU each pipeline call is dominated by fixed per-call cost, so the
texts of an image are sent together (``ner.gpu_batch_size``). On CPU every
text keeps its own call. Decisions must be identical either way, and an
NER error must still only fail closed on the text that caused it.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from monai_aegis.transforms.ner_classifier import PHIClassifier
from monai_aegis.transforms.pixel import detect_text

NER_CFG = {
    'phi_labels': ['PATIENT', 'HCW', 'HOSPITAL', 'ID', 'DATE', 'PHONE'],
    'clinical_allowlist': ['lung'],
    'clinical_patterns': [r'\d+\.?\d*\s*(cm|mm|MHz)$'],
    'phi_heuristic_patterns': [r'\b\d{2}/\d{2}/\d{4}\b'],
    'age_patterns': [r'(?i)\b\d{1,3}\s*Y\b'],
}

TEXTS = ["Robinson,", "Brandy", "LUNG", "3.5 MHz", "Gain 52", "08/01/2021", "Whitfield", "Zone 9"]
LINES = [["Robinson,", "Brandy"], ["Dr", "Whitfield", "LUNG"], ["Gain 52", "Zone 9"], ["LUNG", "3.5 MHz"]]


class FakePipe:
    """NER stand-in that records its calls. Tags listed names (PATIENT)
    wherever they occur; raises for texts containing a `fail_on` string,
    failing the whole call when given a list, as a real batch would."""

    def __init__(self, device_type, names=('Robinson', 'Brandy', 'Whitfield'), fail_on=()):
        self.device = SimpleNamespace(type=device_type)
        self.names, self.fail_on, self.calls = names, fail_on, []

    def _one(self, text):
        if any(f in text for f in self.fail_on):
            raise RuntimeError('boom')
        out = []
        for needle in self.names:
            start = text.find(needle)
            if start >= 0:
                out.append({'entity_group': 'PATIENT', 'score': 0.99, 'word': needle,
                            'start': start, 'end': start + len(needle)})
        return out

    def __call__(self, inputs, batch_size=None):
        self.calls.append((inputs, batch_size))
        if isinstance(inputs, list):
            return [self._one(t) for t in inputs]
        return self._one(inputs)


def classifier(pipe, **ner_overrides):
    clf = PHIClassifier({'ner': {**NER_CFG, **ner_overrides}})
    clf._thread_local.pipeline = pipe
    return clf


class TestCpuKeepsOneCallPerText(unittest.TestCase):

    def test_classify_texts_calls_once_per_text_with_a_string(self):
        pipe = FakePipe('cpu')
        classifier(pipe).classify_texts(TEXTS)
        # LUNG / 3.5 MHz (clinical) and the date (heuristic) never reach NER.
        self.assertEqual(len(pipe.calls), 5)
        self.assertTrue(all(isinstance(text, str) and bs is None for text, bs in pipe.calls))

    def test_classify_lines_calls_once_per_line(self):
        pipe = FakePipe('cpu')
        classifier(pipe).classify_lines(LINES)
        self.assertEqual(len(pipe.calls), 3)          # the all-clinical line needs no NER
        self.assertTrue(all(isinstance(text, str) for text, _ in pipe.calls))

    def test_pipeline_without_a_real_device_is_not_batched(self):
        pipe = MagicMock(side_effect=lambda text: [])   # what most tests install
        classifier(pipe).classify_texts(["Brandy", "Whitfield"])
        self.assertEqual(pipe.call_count, 2)


class TestGpuBatchesPerImage(unittest.TestCase):

    def test_classify_texts_is_one_batched_call_with_cpu_results(self):
        gpu, cpu = FakePipe('cuda'), FakePipe('cpu')
        got = classifier(gpu).classify_texts(TEXTS)
        self.assertEqual(got, classifier(cpu).classify_texts(TEXTS))
        self.assertEqual(got, [True, True, False, False, False, True, True, False])
        self.assertEqual(len(gpu.calls), 1)
        inputs, batch_size = gpu.calls[0]
        self.assertEqual(len(inputs), 5)
        self.assertEqual(batch_size, 32)

    def test_classify_lines_is_one_batched_call_with_cpu_results(self):
        gpu, cpu = FakePipe('cuda'), FakePipe('cpu')
        got = classifier(gpu).classify_lines(LINES)
        self.assertEqual(got, classifier(cpu).classify_lines(LINES))
        self.assertEqual(got, [[True, True], [False, True, False], [False, False], [False, False]])
        self.assertEqual(len(gpu.calls), 1)
        self.assertEqual(len(gpu.calls[0][0]), 3)

    def test_classify_line_matches_classify_lines(self):
        clf = classifier(FakePipe('cuda'))
        self.assertEqual([clf.classify_line(line) for line in LINES], clf.classify_lines(LINES))

    def test_single_text_is_a_plain_call(self):
        gpu = FakePipe('cuda')
        classifier(gpu).classify_texts(["Brandy"])
        self.assertEqual(gpu.calls, [("The report mentions Brandy.", None)])

    def test_batch_size_from_config_and_zero_disables(self):
        gpu = FakePipe('cuda')
        classifier(gpu, gpu_batch_size=8).classify_texts(TEXTS)
        self.assertEqual(gpu.calls[0][1], 8)
        gpu = FakePipe('cuda')
        classifier(gpu, gpu_batch_size=0).classify_texts(TEXTS)
        self.assertEqual(len(gpu.calls), 5)

    def test_failed_batch_retries_per_text_and_fails_closed_only_there(self):
        # "Zone 9" makes NER raise: the batch fails, the retry isolates it.
        gpu = FakePipe('cuda', fail_on=('Zone',))
        with self.assertLogs('monai_aegis.transforms.ner_classifier', level='WARNING'):
            got = classifier(gpu).classify_texts(TEXTS)
        self.assertEqual(got, [True, True, False, False, False, True, True, True])
        self.assertEqual(len(gpu.calls), 1 + 5)       # failed batch, then one call per text
        gpu = FakePipe('cuda', fail_on=('Zone',))
        with self.assertLogs('monai_aegis.transforms.ner_classifier', level='WARNING'):
            got = classifier(gpu).classify_lines(LINES)
        self.assertEqual(got, [[True, True], [False, True, False], [True, True], [False, False]])

    def test_detect_text_makes_two_model_calls_per_image(self):
        """Fragments in one call, then every split line in one call."""
        def box(x0, y0, x1, y1):
            return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        reader = MagicMock()
        reader.readtext.return_value = [
            (box(1, 7, 92, 25), "Robinson,", 1.0), (box(101, 7, 161, 25), "Brandy", 1.0),
            (box(5, 43, 60, 61), "Gain 52", 0.95), (box(66, 43, 120, 61), "Zone 9", 0.99),
            (box(5, 80, 40, 98), "Dr", 0.9), (box(46, 80, 140, 98), "Whitfield", 0.9),
            (box(431, 7, 473, 23), "LUNG", 1.0),
        ]
        img = np.zeros((120, 500, 3), dtype=np.uint8)
        cfg = {'ocr': {'redaction_padding': 0}, 'ner': {}}
        gpu, cpu = FakePipe('cuda'), FakePipe('cpu')
        gpu_boxes, gpu_stats = detect_text(img, reader, cfg, ner_classifier=classifier(gpu))
        cpu_boxes, cpu_stats = detect_text(img, reader, cfg, ner_classifier=classifier(cpu))
        self.assertEqual(gpu_boxes, cpu_boxes)
        self.assertEqual(gpu_stats, cpu_stats)
        self.assertEqual(len(gpu.calls), 2)
        self.assertGreater(len(cpu.calls), 2)


if __name__ == "__main__":
    unittest.main()

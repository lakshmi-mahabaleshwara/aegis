"""``ocr.low_confidence_action``: hold the file for review (default), or redact the unreadable text.

Text OCR reads below ``ocr.confidence_threshold`` is never classified, so it
could be PHI. ``review`` keeps it visible and sends the file to the review
folder; ``redact`` blacks it out like PHI and lets the file through.
"""
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest

import monai_aegis.config
from monai_aegis import dicom_runner, envelope
from monai_aegis.config.config_loader import load_config
from monai_aegis.transforms import context_keys as ckeys
from monai_aegis.transforms.context_keys import ck
from monai_aegis.transforms.pixel import RedactPixelPHI, apply_redaction, detect_text, low_confidence_action


PACKAGED_CONFIG = os.path.join(os.path.dirname(monai_aegis.config.__file__), "config.yaml")


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def image_and_reader():
    """One confident word and one unreadable word, both white on black."""
    img = np.zeros((40, 300, 3), dtype=np.uint8)
    img[10:24, 10:60:4] = 250                  # confident, kept ("LUNG")
    img[10:24, 200:240:4] = 250                # unreadable (confidence 0.2)
    reader = MagicMock()
    reader.readtext.return_value = [(box(8, 8, 62, 26), "LUNG", 0.99), (box(198, 8, 242, 26), "0-7: No", 0.2)]
    return img, reader


def config(action=None):
    ocr = {'confidence_threshold': 0.4, 'redaction_padding': 0}
    if action is not None:
        ocr['low_confidence_action'] = action
    return {'ocr': ocr, 'safelist': [r'^LUNG$']}


class TestDetectText(unittest.TestCase):

    def test_review_is_the_default_and_unchanged(self):
        img, reader = image_and_reader()
        for cfg in (config(), config('review'), config(' Review ')):
            bboxes, stats = detect_text(img, reader, cfg)
            self.assertEqual(stats['low_confidence_count'], 1)
            self.assertEqual(stats['low_confidence_redacted_count'], 0)
            self.assertEqual(bboxes, [])
            self.assertEqual(sorted(d['decision'] for d in stats['detections']), ['low_confidence', 'safelisted'])
            np.testing.assert_array_equal(apply_redaction(img, bboxes), img)

    def test_redact_blacks_out_the_unreadable_text_and_does_not_hold_the_file(self):
        img, reader = image_and_reader()
        bboxes, stats = detect_text(img, reader, config('redact'))
        out = apply_redaction(img, bboxes)
        self.assertEqual(stats['low_confidence_count'], 0)          # what the runners hold files on
        self.assertEqual(stats['low_confidence_redacted_count'], 1)
        self.assertEqual(stats['redacted_count'], 1)
        self.assertEqual(sorted(d['decision'] for d in stats['detections']), ['low_confidence_redacted', 'safelisted'])
        self.assertFalse(out[8:26, 198:242].any(), "unreadable text still visible")
        np.testing.assert_array_equal(out[8:26, 8:62], img[8:26, 8:62], "confident clinical text blanked")

    def test_unknown_value_is_refused(self):
        img, reader = image_and_reader()
        for bad in ('redcat', '', 1):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                detect_text(img, reader, config(bad))
        self.assertEqual(low_confidence_action({}), 'review')

    def test_packaged_config_keeps_review(self):
        self.assertEqual(low_confidence_action(load_config(PACKAGED_CONFIG)), 'review')


class TestVolumeStats(unittest.TestCase):

    def test_keyframe_counts_are_summed(self):
        def fake_detect_text(frame, reader, cfg, ner=None):
            return [box(0, 0, 2, 2)], {
                'total_detections': 1, 'low_confidence_count': 0, 'low_confidence_redacted_count': 1,
                'safelisted_count': 0, 'ner_classified_count': 0, 'redacted_count': 1,
                'detections': [{'bbox': [0, 0, 2, 2], 'ocr_text': 'x', 'confidence': 0.2,
                                'decision': 'low_confidence_redacted'}]}

        transform = RedactPixelPHI(load_config(PACKAGED_CONFIG))
        volume = np.full((1, 5, 16, 16), 200, dtype=np.uint8)
        with patch('monai_aegis.transforms.pixel.detect_text', side_effect=fake_detect_text), \
             patch.object(RedactPixelPHI, 'reader', new_callable=PropertyMock, return_value=None), \
             patch.object(RedactPixelPHI, 'ner_classifier', new_callable=PropertyMock, return_value=None):
            _, stats = transform.redact(volume)
        scanned = stats['keyframe_stats']['keyframes_scanned']
        self.assertGreater(scanned, 0)
        self.assertEqual(stats['low_confidence_redacted_count'], scanned)
        self.assertEqual(stats['low_confidence_count'], 0)


class TestRunnerAndEnvelope(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.inp, self.out = os.path.join(self.tmp, "in"), os.path.join(self.tmp, "out")
        os.makedirs(self.inp), os.makedirs(self.out)
        self.paths = dicom_runner.RunnerPaths(
            config_path="", input_dir=self.inp, output_dir=self.out,
            not_processed_dir=os.path.join(self.tmp, "review"), pipeline_input_dir=self.inp,
            dataloader_num_workers=0)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _result(self, name, low, low_redacted):
        src, dst = os.path.join(self.inp, name), os.path.join(self.out, name)
        for p in (src, dst):
            open(p, "wb").close()
        return {"file_path": src,
                ck("image", ckeys.SAVED_PATH): dst,
                ck("image", ckeys.REDACTION_STATS): {"low_confidence_count": low,
                                                     "low_confidence_redacted_count": low_redacted}}

    def test_redacted_unreadable_text_does_not_hold_the_file(self):
        summary = dicom_runner.RunSummary()
        dicom_runner._handle_single_result(self._result("a.dcm", 0, 3), self.paths, summary, "processed")
        self.assertEqual((summary.processed, summary.not_processed), (1, 0))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "review", "a.dcm")))

    def test_unreadable_text_left_for_review_still_holds_the_file(self):
        summary = dicom_runner.RunSummary()
        dicom_runner._handle_single_result(self._result("b.dcm", 2, 0), self.paths, summary, "processed")
        self.assertEqual((summary.processed, summary.not_processed), (0, 1))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "review", "b.dcm")))

    def test_envelope_counts_the_new_decision_and_needs_no_review(self):
        unread = {"bbox": [1, 2, 3, 4], "ocr_text": "y", "confidence": 0.2, "decision": "low_confidence_redacted"}
        result = {"image_meta_dict": {"filename_or_obj": "/in/a.dcm"},
                  "image_redaction_stats": {"detections": [
                      {"bbox": [1, 2, 3, 4], "ocr_text": "x", "confidence": 0.9, "decision": "redacted"},
                      dict(unread), dict(unread)]},
                  "image_tag_actions": []}
        summary = envelope.summarize_result(result)
        self.assertEqual(summary["pixel_decisions"],
                         {"redacted": 1, "safelisted": 0, "low_confidence": 0, "low_confidence_redacted": 2})
        self.assertIs(summary["needs_manual_review"], False)
        pytest.importorskip("jsonschema")
        env = envelope.build_envelope(input_path="/in", output_dir="/out", mode="auto",
                                      files=[envelope.file_entry("a.dcm", "dicom", summary, ["/out/a.dcm"])])
        envelope.validate_envelope(env)


if __name__ == "__main__":
    unittest.main()

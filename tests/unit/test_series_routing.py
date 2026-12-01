"""Series mode processes every multi-frame file (cine loop) as a single file.

Stacked with other files of its series, a cine loop made a volume the
redaction could not handle, so the whole series went to review unprocessed.
Series made only of single-frame files are planned exactly as before.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from monai_aegis import dicom_runner
from monai_aegis.transforms.discovery import discover_dicoms, group_into_series

ROWS, COLS = 16, 20


def _write(path, series_uid, frames=1, instance=1):
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1" if frames > 1 else "1.2.840.10008.5.1.4.1.1.6.1"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = fm.MediaStorageSOPClassUID, fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.3", series_uid
    ds.Modality, ds.InstanceNumber = "US", instance
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = ROWS, COLS, 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.PixelData = np.zeros((frames, ROWS, COLS), np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)


class TestPlanSeriesItems(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _add(self, folder, name, series_uid, frames=1, instance=1):
        path = os.path.join(self.tmp, folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _write(path, series_uid, frames, instance)
        return path

    def _plan(self):
        groups = group_into_series(discover_dicoms(self.tmp))
        singles, series = dicom_runner._plan_series_items(groups)
        return ({os.path.basename(item["image"]) for item in singles},
                [sorted(os.path.basename(u) for u in item["image"]) for item in series])

    def test_stills_only_series_is_unchanged(self):
        for i in range(3):
            self._add("ct", f"s{i}.dcm", "1.1", instance=i + 1)
        singles, series = self._plan()
        self.assertEqual(singles, set())
        self.assertEqual(series, [["s0.dcm", "s1.dcm", "s2.dcm"]])

    def test_clips_sharing_a_series_are_processed_alone(self):
        self._add("exam", "clip0.dcm", "2.2", frames=5, instance=1)
        self._add("exam", "clip1.dcm", "2.2", frames=5, instance=2)
        self._add("exam", "still.dcm", "2.2", instance=3)
        singles, series = self._plan()
        self.assertEqual(singles, {"clip0.dcm", "clip1.dcm", "still.dcm"})
        self.assertEqual(series, [])

    def test_clip_beside_stills_leaves_the_stills_as_a_series(self):
        self._add("exam", "clip.dcm", "3.3", frames=5, instance=1)
        self._add("exam", "still0.dcm", "3.3", instance=2)
        self._add("exam", "still1.dcm", "3.3", instance=3)
        singles, series = self._plan()
        self.assertEqual(singles, {"clip.dcm"})
        self.assertEqual(series, [["still0.dcm", "still1.dcm"]])

    def test_lone_clip_is_a_single_file_as_before(self):
        self._add("exam", "clip.dcm", "4.4", frames=5)
        singles, series = self._plan()
        self.assertEqual(singles, {"clip.dcm"})
        self.assertEqual(series, [])

    def test_unreadable_frame_count_counts_as_one(self):
        for value in (None, "", "x", 0):
            self.assertEqual(dicom_runner._frame_count(type("S", (), {"number_of_frames": value})()), 1)


if __name__ == "__main__":
    unittest.main()

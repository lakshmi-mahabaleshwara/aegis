"""``runtime.max_decoded_pixel_mb``: inputs whose decoded pixels are too large are not processed.

The size comes from the header (rows x columns x samples x frames x bytes),
so the check runs before any pixel is decoded, whatever the compression.
The runners send such inputs to review with their own reason, counted as
not processed rather than as errors.
"""
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from monai_aegis import dicom_runner
from monai_aegis.transforms.dicom_pixels import MB, check_pixel_size, decoded_size, pixel_size_limit
from monai_aegis.transforms.exceptions import DicomLoadError, PixelDataTooLargeError
from monai_aegis.transforms.io import LoadDicomRawd
from monai_aegis.transforms.series_io import LoadDicomSeriesd


def _write(path, frames=1, rows=16, cols=20, samples=1, series_uid=None):
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = fm.MediaStorageSOPClassUID, fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.3", series_uid or generate_uid()
    ds.Modality = "OT"
    ds.Rows, ds.Columns, ds.SamplesPerPixel = rows, cols, samples
    ds.PhotometricInterpretation = "RGB" if samples == 3 else "MONOCHROME2"
    if samples == 3:
        ds.PlanarConfiguration = 0
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    shape = (frames, rows, cols) + ((samples,) if samples > 1 else ())
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.PixelData = np.zeros(shape if frames > 1 else shape[1:], np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)


def _config(limit_mb):
    return {"runtime": {"max_decoded_pixel_mb": limit_mb}, "tokenization": {"salt": "s"}}


class TestDecodedSize(unittest.TestCase):

    def test_from_header(self):
        ds = pydicom.Dataset()
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.BitsAllocated, ds.NumberOfFrames = 600, 800, 3, 8, 300
        self.assertEqual(decoded_size(ds), 600 * 800 * 3 * 300)
        ds.BitsAllocated, ds.SamplesPerPixel = 16, 1
        del ds.NumberOfFrames
        self.assertEqual(decoded_size(ds), 600 * 800 * 2)

    def test_no_image_counts_as_zero(self):
        self.assertEqual(decoded_size(pydicom.Dataset()), 0)


class TestLimitSetting(unittest.TestCase):

    def test_values(self):
        self.assertIsNone(pixel_size_limit(None))
        self.assertIsNone(pixel_size_limit({}))
        self.assertIsNone(pixel_size_limit({"runtime": {}}))
        self.assertIsNone(pixel_size_limit(_config(0)))
        self.assertEqual(pixel_size_limit(_config(4096)), 4096 * MB)
        self.assertEqual(pixel_size_limit(_config(0.5)), MB // 2)

    def test_invalid_values_are_rejected(self):
        for bad in (-1, "4096", True, [1]):
            with self.assertRaises(ValueError):
                pixel_size_limit(_config(bad))

    def test_message_names_the_size_and_the_setting(self):
        ds = pydicom.Dataset()
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.BitsAllocated, ds.NumberOfFrames = 1024, 1024, 1, 8, 10
        check_pixel_size([ds], 10 * MB, "a.dcm", "T")              # exactly at the limit: allowed
        with self.assertRaises(PixelDataTooLargeError) as ctx:
            check_pixel_size([ds], 9 * MB, "a.dcm", "T")
        message = str(ctx.exception)
        self.assertIn("10 MB", message)
        self.assertIn("10 frames of 1024x1024x1, 8-bit", message)
        self.assertIn("runtime.max_decoded_pixel_mb (9 MB)", message)
        with self.assertRaises(PixelDataTooLargeError) as ctx:
            check_pixel_size([ds], MB // 2, "a.dcm", "T")
        self.assertIn("(0.5 MB)", str(ctx.exception))                # small limits are not rounded to 0
        self.assertIsInstance(ctx.exception, DicomLoadError)


class TestLoaders(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_single_file_rejected_before_decoding(self):
        path = os.path.join(self.tmp, "cine.dcm")
        _write(path, frames=40, rows=64, cols=64, samples=3)            # 480 KB decoded
        loader = LoadDicomRawd(keys=["image"], config=_config(0.25))
        with patch("monai_aegis.transforms.io.take_pixels", side_effect=AssertionError("decoded")):
            with self.assertRaises(PixelDataTooLargeError):
                loader({"image": path})

    def test_single_file_within_limit_and_without_a_limit(self):
        path = os.path.join(self.tmp, "cine.dcm")
        _write(path, frames=40, rows=64, cols=64, samples=3)
        for config in (_config(1), _config(0), None):
            result = LoadDicomRawd(keys=["image"], config=config)({"image": path})
            self.assertEqual(tuple(result["image"].shape), (3, 40, 64, 64))

    def test_series_total_is_checked(self):
        paths = []
        for i in range(3):                                             # 3 x 200 KB
            paths.append(os.path.join(self.tmp, f"s{i}.dcm"))
            _write(paths[-1], rows=400, cols=500, series_uid="1.2.3.4")
        with self.assertRaises(PixelDataTooLargeError):                # not wrapped as SeriesLoadError
            LoadDicomSeriesd(keys=["image"], config=_config(0.5))({"image": paths})
        result = LoadDicomSeriesd(keys=["image"], config=_config(1))({"image": paths})
        self.assertEqual(tuple(result["image"].shape), (1, 3, 400, 500))


class TestRunnerHandling(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.inp = os.path.join(self.tmp, "in")
        self.review = os.path.join(self.tmp, "review")
        os.makedirs(self.inp)
        self.paths = dicom_runner.RunnerPaths(
            config_path="", input_dir=self.inp, output_dir=os.path.join(self.tmp, "out"),
            not_processed_dir=self.review, pipeline_input_dir=self.inp, dataloader_num_workers=0,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _failing(self, exc):
        def pipeline(data):
            try:
                raise exc
            except Exception as inner:                  # MONAI wraps transform errors
                raise RuntimeError("applying transform <LoadDicomRawd>") from inner
        return dicom_runner.SafeTransformPipeline(pipeline)

    def test_too_large_goes_to_review_as_not_processed(self):
        src = os.path.join(self.inp, "big.dcm")
        open(src, "wb").close()
        data = self._failing(PixelDataTooLargeError("too big", uri=src))({"image": src})
        self.assertEqual(data["error_reason"], dicom_runner.ERROR_REASON_TOO_LARGE)
        self.assertNotIn("error_trace", data)

        summary = dicom_runner.RunSummary()
        with self.assertLogs(dicom_runner.logger, "WARNING") as logs:
            self.assertTrue(dicom_runner._handle_error_result(data, self.paths, summary, dicom_runner.REASON_ERROR))
        self.assertTrue(any("NOT PROCESSED (TOO LARGE)" in line for line in logs.output))
        self.assertTrue(os.path.exists(os.path.join(self.review, "big.dcm")))
        self.assertEqual((summary.not_processed, summary.errors), (1, 0))

    def test_other_errors_are_unchanged(self):
        src = os.path.join(self.inp, "bad.dcm")
        open(src, "wb").close()
        data = self._failing(DicomLoadError("broken", uri=src))({"image": src})
        self.assertNotIn("error_reason", data)
        self.assertIn("error_trace", data)
        summary = dicom_runner.RunSummary()
        with self.assertLogs(dicom_runner.logger, "WARNING") as logs:
            dicom_runner._handle_error_result(data, self.paths, summary, dicom_runner.REASON_ERROR)
        self.assertTrue(any("NOT PROCESSED (ERROR)" in line for line in logs.output))
        self.assertEqual((summary.not_processed, summary.errors), (0, 1))

    def test_too_large_series_counts_every_file(self):
        files = []
        for i in range(3):
            files.append(os.path.join(self.inp, f"{i}.dcm"))
            open(files[-1], "wb").close()
        data = {"image": files, "error": "too big", "error_reason": dicom_runner.ERROR_REASON_TOO_LARGE}
        summary = dicom_runner.RunSummary()
        dicom_runner._handle_error_result(data, self.paths, summary, f"{dicom_runner.REASON_ERROR}: Series s")
        self.assertEqual((summary.not_processed, summary.errors), (3, 0))


if __name__ == "__main__":
    unittest.main()

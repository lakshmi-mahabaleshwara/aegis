"""Cine loops streamed a frame at a time (``runtime.stream_multiframe``) give the same results.

Most tests run the single-file pipeline twice on the same file, streamed and
loaded whole, and require the same output file bytes, redaction stats, tag
actions, mask and in-memory pixels. OCR is a deterministic fake that reads
any bright block as text.
"""
import os
import pickle
import shutil
import tempfile
import unittest
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pydicom
import torch.multiprocessing  # noqa: F401  registers the DataLoader workers' tensor reductions
from monai.data import MetaTensor
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import (ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian,
                         RLELossless, generate_uid)

from monai_aegis import dicom_runner
from monai_aegis.transforms.exceptions import DicomSaveError, PixelDataTooLargeError
from monai_aegis.transforms.frame_stream import FrameStream, MultiFrameSource, read_multiframe_header
from monai_aegis.transforms.io import LoadDicomRawd, SaveDicom
from monai_aegis.transforms.pipeline import build_pipeline

FRAMES, H, W = 7, 40, 96
TEXT = (slice(4, 14), slice(6, 60))          # burnt-in "PHI", the brightest pixels


class FakeReader:
    """Stands in for easyocr.Reader: one detection covering any bright block."""

    def readtext(self, image, **_):
        gray = image if image.ndim == 2 else image.max(axis=-1)
        ys, xs = np.where(gray > 200)
        if not len(ys):
            return []
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        return [([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "SMITH JOHN", 0.99)]


def _pixels(frames, rows, cols, dtype, rgb, low, high, text):
    rng = np.random.default_rng(frames * rows + cols)
    px = rng.integers(low, high, size=(frames, rows, cols)).astype(np.int64)
    px[:, TEXT[0], TEXT[1]] = text
    px[::2, 6, 10:14] = 0                    # already black inside the text on some frames
    px = px.astype(dtype)
    return np.repeat(px[..., None], 3, axis=-1) if rgb else px


def _write(path, *, rgb=False, dtype=np.uint8, ts=ExplicitVRLittleEndian, frames=FRAMES, rows=H,
           cols=W, low=40, high=160, text=255, bits_stored=None, planar=0, modality="OT",
           extra=None):
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7.3"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = fm.MediaStorageSOPClassUID, fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.3", generate_uid()
    ds.PatientName, ds.PatientID, ds.Modality = "Doe^Jane", "MRN123", modality
    ds.FrameTime, ds.NumberOfFrames = "33.3", frames
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel = 3 if rgb else 1
    ds.PhotometricInterpretation = "RGB" if rgb else "MONOCHROME2"
    if rgb:
        ds.PlanarConfiguration = planar
    itemsize = np.dtype(dtype).itemsize
    ds.BitsAllocated, ds.BitsStored = 8 * itemsize, bits_stored or 8 * itemsize
    ds.HighBit, ds.PixelRepresentation = ds.BitsStored - 1, int(np.issubdtype(dtype, np.signedinteger))
    px = _pixels(frames, rows, cols, dtype, rgb, low, high, text)
    stored = np.transpose(px, (0, 3, 1, 2)) if rgb and planar else px
    if ts == ExplicitVRBigEndian:
        stored = stored.astype(stored.dtype.newbyteorder(">"))
    ds.PixelData = np.ascontiguousarray(stored).tobytes()
    if extra:
        extra(ds)
    if ts == RLELossless:
        ds.compress(RLELossless, encoding_plugin="pydicom")
    else:
        ds.file_meta.TransferSyntaxUID = ts
    pydicom.dcmwrite(path, ds, enforce_file_format=True)      # dcmwrite: it can write Big Endian
    return px


def _np(image):
    return image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)


class _Tmp(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.inp = os.path.join(self.tmp, "in")
        os.makedirs(self.inp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name="cine.dcm"):
        return os.path.join(self.inp, name)

    def run_pipeline(self, path, stream):
        overlay = os.path.join(self.tmp, f"overlay_{stream}.yaml")
        Path(overlay).write_text(f"ner:\n  enabled: false\nruntime:\n  stream_multiframe: {str(stream).lower()}\n")
        with patch("monai_aegis.transforms.pixel.easyocr.Reader", return_value=FakeReader()):
            pipeline = build_pipeline(output_dir=os.path.join(self.tmp, f"out_{stream}"),
                                      input_dir=self.inp, overlay_path=overlay)
            return pipeline({"image": path})


class TestStreamedPipelineMatchesInMemory(_Tmp):

    def _compare(self, streamed=True, redacts=True, **write_kw):
        path = self.path()
        _write(path, **write_kw)
        on, off = self.run_pipeline(path, True), self.run_pipeline(path, False)

        self.assertEqual(isinstance(on["image"], MultiFrameSource), streamed)
        self.assertIsInstance(off["image"], MetaTensor)
        self.assertEqual(Path(on["image_saved_path"]).read_bytes(), Path(off["image_saved_path"]).read_bytes())
        self.assertEqual(on["image_redaction_stats"], off["image_redaction_stats"])
        self.assertEqual(on["image_tag_actions"], off["image_tag_actions"])
        np.testing.assert_array_equal(on["image_redaction_mask"], off["image_redaction_mask"])
        self.assertEqual(on["image_redaction_mask"].shape, (write_kw.get("rows", H), write_kw.get("cols", W)))
        on_px, off_px = _np(on["image"]), _np(off["image"])
        self.assertEqual((on_px.dtype, on_px.shape), (off_px.dtype, off_px.shape))
        np.testing.assert_array_equal(on_px, off_px)
        if redacts is not None:
            self.assertEqual(on["image_redaction_stats"]["redacted_count"] > 0, redacts)

        out = pydicom.dcmread(on["image_saved_path"])
        if write_kw.get("cols", W) not in (3, 4):   # injection reads (D, H, 3|4) as single-frame colour
            self.assertEqual(int(out.NumberOfFrames), write_kw.get("frames", FRAMES))
        self.assertNotEqual(str(out.PatientName), "Doe^Jane")
        return on, out

    def test_rgb(self):
        self._compare(rgb=True)

    def test_grayscale(self):
        self._compare()

    def test_12_bit(self):
        self._compare(dtype=np.uint16, low=200, high=2000, text=4000, bits_stored=12)

    def test_signed(self):
        self._compare(dtype=np.int16, low=-1000, high=1000, text=1500)

    def test_big_endian(self):
        def lut(ds):
            ds.add_new(0x00281101, "US", [256, 0, 16])
            ds.add_new(0x00281201, "OW", np.arange(0, 4096, 16, dtype=">u2").tobytes())
        _, out = self._compare(dtype=np.uint16, low=200, high=2000, text=4000, ts=ExplicitVRBigEndian, extra=lut)
        self.assertEqual(out.file_meta.TransferSyntaxUID, ExplicitVRLittleEndian)

    def test_rle_16_bit(self):
        self._compare(dtype=np.uint16, low=200, high=2000, text=4000, ts=RLELossless)

    def test_implicit_vr(self):
        self._compare(dtype=np.uint16, low=200, high=2000, text=4000, ts=ImplicitVRLittleEndian)

    def test_odd_length_is_padded_like_bytes(self):
        self._compare(rows=41, cols=95)                    # 41 x 95 x 7 bytes: odd

    def test_planar_rgb(self):
        self._compare(rgb=True, planar=1)

    def test_elements_after_pixel_data_and_nested_images(self):
        def extra(ds):
            icon = Dataset()
            icon.Rows, icon.Columns, icon.SamplesPerPixel = 8, 8, 1
            icon.PhotometricInterpretation, icon.BitsAllocated, icon.BitsStored = "MONOCHROME2", 8, 8
            icon.HighBit, icon.PixelRepresentation = 7, 0
            icon.PixelData = np.full((8, 8), 77, np.uint8).tobytes()
            ds.IconImageSequence = Sequence([icon])
            ds.add_new(0xFFFCFFFC, "OB", b"\x00" * 16)    # Data Set Trailing Padding
        self._compare(rgb=True, extra=extra)

    def test_ultrasound_regions(self):
        def regions(ds):
            region = Dataset()
            region.RegionSpatialFormat, region.RegionDataType, region.RegionFlags = 1, 1, 0
            region.RegionLocationMinX0, region.RegionLocationMinY0 = 0, 20
            region.RegionLocationMaxX1, region.RegionLocationMaxY1 = W - 1, H - 1
            ds.SequenceOfUltrasoundRegions = Sequence([region])
        on, _ = self._compare(rgb=True, modality="US", extra=regions)
        self.assertTrue(on["image_redaction_stats"]["us_region_mask_applied"])

    def test_nearly_blank_loop_takes_the_in_memory_path(self):
        # Values of 0 and 1 only are rescaled as a whole: not streamed.
        self._compare(streamed=False, redacts=None, low=0, high=2, text=1)

    def test_grayscale_3_or_4_pixels_wide_is_not_streamed(self):
        self._compare(streamed=False, redacts=None, cols=4)


class TestHeader(_Tmp):

    def test_header_is_complete_but_for_pixel_data(self):
        path = self.path()
        _write(path, dtype=np.uint16, low=200, high=2000, text=4000,
               extra=lambda ds: ds.add_new(0xFFFCFFFC, "OB", b"\x00" * 8))
        ds, vr = read_multiframe_header(path)
        self.assertEqual(vr, "OW")
        self.assertNotIn(0x7FE00010, ds)
        self.assertIn(0xFFFCFFFC, ds)                        # read past the skipped pixel data
        self.assertIsNone(ds.buffer)
        whole = pydicom.dcmread(path)
        del whole.PixelData
        self.assertEqual([e.tag for e in ds], [e.tag for e in whole])

    def test_other_files_are_not_streamed(self):
        single = self.path("single.dcm")
        _write(single, frames=1)
        self.assertIsNone(read_multiframe_header(single))
        text = self.path("note.txt")
        Path(text).write_text("not a DICOM")
        self.assertIsNone(read_multiframe_header(text))
        self.assertIsNone(read_multiframe_header(self.path("missing.dcm")))


class TestLoader(_Tmp):

    def test_off_without_a_config_that_turns_it_on(self):
        path = self.path()
        _write(path)
        for config in (None, {}, {"runtime": {"stream_multiframe": False}}):
            self.assertIsInstance(LoadDicomRawd(keys=["image"], config=config)({"image": path})["image"], MetaTensor)

    def test_streamed_load_writes_the_same_keys(self):
        path = self.path()
        _write(path, rgb=True)
        streamed = LoadDicomRawd(keys=["image"], config={"runtime": {"stream_multiframe": True}})({"image": path})
        whole = LoadDicomRawd(keys=["image"])({"image": path})
        source = streamed["image"]
        self.assertIsInstance(source, MultiFrameSource)
        self.assertEqual(set(streamed), set(whole))
        self.assertEqual(source.shape, tuple(whole["image"].shape))
        self.assertIs(streamed["image_meta_dict"], source.meta)
        self.assertEqual(sorted(map(str, source.meta)), sorted(map(str, whole["image_meta_dict"])))
        for k, v in whole["image_meta_dict"].items():
            if k != "affine":
                self.assertEqual(source.meta[k], v, k)
        self.assertNotIn(0x7FE00010, streamed["image_dicom_dataset"])
        np.testing.assert_array_equal(np.asarray(source), _np(whole["image"]))     # not redacted yet
        self.assertEqual(dicom_runner._resolve_file_path(streamed), path)          # runners find the file

    def test_size_limit_applies(self):
        path = self.path()
        _write(path, rgb=True)                                # 7 x 40 x 96 x 3 = 80,640 bytes
        config = {"runtime": {"stream_multiframe": True, "max_decoded_pixel_mb": 0.05}}
        with self.assertRaises(PixelDataTooLargeError):
            LoadDicomRawd(keys=["image"], config=config)({"image": path})


class TestStream(_Tmp):

    def _source(self, **kw):
        path = self.path()
        px = _write(path, **kw)
        ds, vr = read_multiframe_header(path)
        source = MultiFrameSource.open(path, None, ds, vr)
        region = np.zeros(source.frame_shape[:2], bool)
        region[TEXT] = True
        return source.with_redaction(region, (0, 255)), px, region

    def test_bytes_are_the_redacted_volume(self):
        source, px, region = self._source(rows=41, cols=95)  # odd length
        expected = px.copy()
        expected[:, region] = 0
        data = expected.tobytes() + b"\x00"
        stream = source.open_stream()
        self.assertEqual(stream.seek(0, os.SEEK_END), len(data))
        stream.seek(0)
        chunks = iter(lambda: stream.read(1000), b"")             # frame boundaries mid-chunk
        self.assertEqual(b"".join(chunks), data)
        stream.seek(5000)
        self.assertEqual(stream.read(7), data[5000:5007])          # seeking back re-reads
        self.assertEqual(stream.read(), data[5007:])

    def test_pickles_as_a_fresh_stream(self):
        source, _, _ = self._source(rgb=True)
        stream = source.open_stream()
        whole = stream.read()
        for dump in (pickle.dumps, ForkingPickler.dumps):
            copy = pickle.loads(dump(stream))
            self.assertIsInstance(copy, FrameStream)
            self.assertEqual(copy.tell(), 0)
            self.assertEqual(copy.read(), whole)

    def test_closed_stream_raises(self):
        source, _, _ = self._source()
        stream = source.open_stream()
        stream.close()
        with self.assertRaises(ValueError):
            stream.read(10)

    def test_failed_write_leaves_no_file(self):
        source, _, _ = self._source(rgb=True)
        ds = pydicom.dcmread(source.uri)
        del ds.PixelData
        ds.add_new(0x7FE00010, source.pixel_vr, source.open_stream())

        def broken(self, start=0):
            yield b"\x00" * self.frame_bytes
            raise ValueError("frame 1 does not decode")

        saver = SaveDicom(output_dir=os.path.join(self.tmp, "out"), input_dir=self.inp)
        with patch.object(MultiFrameSource, "iter_redacted_bytes", broken):
            with self.assertRaises(DicomSaveError):
                saver(ds, source.uri)
        self.assertEqual(os.listdir(os.path.join(self.tmp, "out")), [])


class TestPipelineWithoutRedaction(_Tmp):

    def test_same_file_as_the_in_memory_path(self):
        # A custom pipeline that never runs RedactPixelPHId: the source has
        # no value range, so it is scrubbed (and saved) the in-memory way.
        from monai_aegis.config.config_loader import load_config
        from monai_aegis.transforms.io import SaveDicomd
        from monai_aegis.transforms.metadata import ScrubDicomMetadatad
        from monai_aegis.transforms.pipeline import DEFAULT_CONFIG_PATH

        path = self.path()
        _write(path, rgb=True)
        config = load_config(DEFAULT_CONFIG_PATH)
        outputs = []
        for stream in (True, False):
            config["runtime"]["stream_multiframe"] = stream
            d = LoadDicomRawd(keys=["image"], config=config, input_dir=self.inp)({"image": path})
            d = ScrubDicomMetadatad(keys=["image"], config=config)(d)
            d = SaveDicomd(keys=["image"], output_dir=os.path.join(self.tmp, f"plain_{stream}"),
                           input_dir=self.inp)(d)
            outputs.append(Path(d["image_saved_path"]).read_bytes())
        self.assertEqual(outputs[0], outputs[1])


class TestWorkerHandOff(_Tmp):

    def test_result_survives_and_writes_the_same_file(self):
        path = self.path()
        _write(path, rgb=True)
        result = self.run_pipeline(path, True)
        back = pickle.loads(ForkingPickler.dumps(result))
        self.assertIsInstance(back["image"], MultiFrameSource)
        again = os.path.join(self.tmp, "again.dcm")
        pydicom.dcmwrite(again, back["image_scrubbed_ds"])
        self.assertEqual(Path(again).read_bytes(), Path(result["image_saved_path"]).read_bytes())


class TestTruncatedFile(_Tmp):

    def test_fewer_frames_than_stated_is_not_written(self):
        path = self.path()
        _write(path, extra=lambda ds: setattr(ds, "PixelData", ds.PixelData[: H * W * (FRAMES - 1)]))
        with self.assertRaises(Exception):
            self.run_pipeline(path, True)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out_True")) and
                         any(files for _, _, files in os.walk(os.path.join(self.tmp, "out_True"))))


if __name__ == "__main__":
    unittest.main()

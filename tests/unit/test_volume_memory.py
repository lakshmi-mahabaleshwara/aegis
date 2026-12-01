"""Cine loops are loaded, redacted and scrubbed without extra full-volume copies.

An 857 MB RGB cine loop was 3.3 GB as float32, and the single-file pipeline
held up to three such copies at once, enough to kill a 12.7 GB Colab
runtime. These tests check each change gives exactly what the old code gave:

- The DICOM loaders keep pixels in their stored dtype (``uint8`` for a
  cine loop) instead of float32, taking pydicom's decoded array without a
  copy; OCR still sees the same normalized image.
- ``RedactPixelPHId(inplace=True)`` (set by the pipeline builders) redacts
  the loader's volume in its own buffer.
- ``ScrubDicomMetadatad`` keeps the redacted array instead of decoding the
  scrubbed dataset back into a new one, and frees pydicom's cached copy of
  the source pixels.
"""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from monai.data import MetaTensor
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian

from monai_aegis.config.config_loader import load_config
from monai_aegis.transforms.dicom_pixels import decoded_dtype, take_pixels
from monai_aegis.transforms.exceptions import PixelRedactionError
from monai_aegis.transforms.io import LoadDicomRaw, _to_channel_first
from monai_aegis.transforms.metadata import ScrubDicomMetadatad
from monai_aegis.transforms.pipeline import DEFAULT_CONFIG_PATH
from monai_aegis.transforms.pixel import RedactPixelPHId

FRAMES, H, W = 9, 48, 96
TEXT = (slice(4, 16), slice(4, 60))     # burnt-in "PHI" block, on every frame


class FakeReader:
    """Stands in for easyocr.Reader: one detection covering any bright block."""

    def readtext(self, image, **_):
        gray = image if image.ndim == 2 else image.max(axis=-1)
        ys, xs = np.where(gray > 200)
        if not len(ys):
            return []
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        return [([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "SMITH JOHN", 0.99)]


def _np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _volume(rgb: bool) -> np.ndarray:
    """``(C, D, H, W)`` float32, as the loader returns a cine loop."""
    rng = np.random.default_rng(0)
    frames = rng.integers(40, 160, size=(FRAMES, H, W)).astype(np.float32)
    frames[:, TEXT[0], TEXT[1]] = 255
    frames[::2, 6, 8:12] = 0         # already black inside the text on some frames
    vol = frames[np.newaxis]
    return np.repeat(vol, 3, axis=0) if rgb else vol


def _config():
    config = load_config(DEFAULT_CONFIG_PATH)
    config["ner"]["enabled"] = False
    return config


def _redact(volume, inplace, us_mask=None):
    data = {"image": MetaTensor(torch.as_tensor(volume)),
            "image_meta_dict": {"filename_or_obj": "cine.dcm"}}
    if us_mask is not None:
        data["image_us_phi_mask"] = us_mask
    with patch("monai_aegis.transforms.pixel.easyocr.Reader", return_value=FakeReader()):
        return RedactPixelPHId(keys=["image"], config=_config(), inplace=inplace)(data)


class TestInPlaceRedaction(unittest.TestCase):

    def _compare(self, rgb, us_mask=None):
        src = _volume(rgb)
        copy_in, inplace_in = src.copy(), src.copy()
        a = _redact(copy_in, inplace=False, us_mask=us_mask)
        b = _redact(inplace_in, inplace=True, us_mask=us_mask)

        # Same pixels, mask and stats as the copying path.
        np.testing.assert_array_equal(_np(a["image"]), _np(b["image"]))
        mask_a, mask_b = a["image_redaction_mask"], b["image_redaction_mask"]
        self.assertEqual((mask_a.dtype, mask_a.shape), (mask_b.dtype, mask_b.shape))
        np.testing.assert_array_equal(mask_a, mask_b)
        self.assertEqual(a["image_redaction_stats"], b["image_redaction_stats"])
        self.assertGreater(int(mask_a.sum()), 0)
        # One (H, W) mask for the whole volume: a pixel counts if redaction
        # changed it on at least one frame.
        self.assertEqual(mask_b.shape, (H, W))
        self.assertFalse(mask_b[6, 8:12].any(), "pixels that were already 0 are not 'redacted'")

        # The copying path leaves its input alone; in place redacts the input's buffer.
        np.testing.assert_array_equal(copy_in, src)
        self.assertTrue(np.shares_memory(_np(b["image"]), inplace_in))
        return src, _np(b["image"])

    def test_grayscale(self):
        self._compare(rgb=False)

    def test_rgb(self):
        src, out = self._compare(rgb=True)
        self.assertTrue((out[:, :, 10, TEXT[1]] == 0).all())     # a text row on every frame

    def test_ultrasound_mask(self):
        us_mask = np.zeros((H, W), dtype=bool)
        us_mask[:, 30:] = True                  # PHI zone: the right part of the frame
        src, out = self._compare(rgb=True, us_mask=us_mask)
        np.testing.assert_array_equal(out[..., :30], src[..., :30])   # diagnostic region kept
        self.assertTrue((out[:, :, TEXT[0], 30:TEXT[1].stop] == 0).all())

    def test_stored_dtype_gives_the_same_result_as_float32(self):
        # The loaders used to hand over float32 and now keep uint8. OCR
        # normalizes both the same way, so the redaction is identical.
        src = _volume(rgb=True)
        as_float = _redact(src.copy(), inplace=False)
        as_uint8 = _redact(src.astype(np.uint8), inplace=True)
        out = _np(as_uint8["image"])
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, _np(as_float["image"]))
        np.testing.assert_array_equal(as_uint8["image_redaction_mask"], as_float["image_redaction_mask"])
        self.assertEqual(as_uint8["image_redaction_stats"], as_float["image_redaction_stats"])

    def test_frames_on_wrong_axis_still_fail_closed(self):
        bad = np.zeros((FRAMES, H, W, 3), dtype=np.float32)      # raw (F, H, W, 3)
        with self.assertRaises(PixelRedactionError):
            _redact(bad, inplace=True)
        self.assertFalse(bad.any())

    def test_single_images_are_still_redacted_on_a_copy(self):
        image = _volume(rgb=True)[:, 0].copy()                    # (C, H, W)
        before = image.copy()
        out = _np(_redact(image, inplace=True)["image"])
        np.testing.assert_array_equal(image, before)
        self.assertTrue((out[:, TEXT[0], TEXT[1]] == 0).all())


def _cine_ds(rgb: bool = True, bits: int = 8):
    """In-memory multi-frame dataset and its pixels: uint8, or uint16 for ``bits=16``."""
    shape = (FRAMES, H, W, 3) if rgb else (FRAMES, H, W)
    dtype = np.uint8 if bits == 8 else np.uint16
    px = np.random.default_rng(1).integers(0, 2 ** min(bits, 12), size=shape).astype(dtype)
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = "1.2.3.4.5.6"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.3.4.5.7", "1.2.3.4.5.8"
    ds.PatientName, ds.Modality = "Doe^Jane", "US"
    ds.NumberOfFrames = FRAMES
    ds.Rows, ds.Columns = H, W
    ds.SamplesPerPixel = 3 if rgb else 1
    ds.PhotometricInterpretation = "RGB" if rgb else "MONOCHROME2"
    if rgb:
        ds.PlanarConfiguration = 0
    ds.BitsAllocated = ds.BitsStored = bits
    ds.HighBit, ds.PixelRepresentation = bits - 1, 0
    ds.PixelData = px.tobytes()
    return ds, px


def _cine_dataset(rgb: bool, stored_dtype: bool = False):
    """uint8 cine loop plus the redacted channel-first input for the scrub.

    As the loader leaves it now (*stored_dtype*: uint8, detached from the
    dataset) or as it used to (float32, decoded pixels cached on the dataset).
    """
    ds, px = _cine_ds(rgb)
    pixels = take_pixels(ds) if stored_dtype else ds.pixel_array.astype(np.float32)
    chw = _to_channel_first(pixels, ds, "cine.dcm")
    chw[:, :, TEXT[0], TEXT[1]] = 0                              # redacted upstream
    return ds, px, chw


class TestLoaderKeepsStoredDtype(unittest.TestCase):

    def _load(self, ds):
        return _np(LoadDicomRaw()("cine.dcm", dataset=ds))

    def test_8bit_rgb_cine_stays_uint8_without_a_copy(self):
        ds, px = _cine_ds(rgb=True)
        decoded = ds.pixel_array                          # what pydicom decodes and caches
        out = self._load(ds)
        self.assertEqual((out.dtype, out.shape), (np.uint8, (3, FRAMES, H, W)))
        np.testing.assert_array_equal(out, np.transpose(px, (3, 0, 1, 2)))
        self.assertTrue(np.shares_memory(out, decoded))   # taken over, not copied...
        self.assertIsNone(ds._pixel_array)                # ...and detached from the dataset
        np.testing.assert_array_equal(ds.pixel_array, px)  # which still decodes its own pixels

    def test_16bit_stays_uint16(self):
        ds, px = _cine_ds(rgb=False, bits=16)
        out = self._load(ds)
        self.assertEqual((out.dtype, out.shape), (np.uint16, (1, FRAMES, H, W)))
        np.testing.assert_array_equal(out[0], px)

    def test_big_endian_file_is_loaded_and_written_in_native_order(self):
        # pydicom decodes a Big Endian file to ">u2": torch rejects that, and
        # storing it as is under Explicit VR Little Endian would byte-swap
        # every pixel of the output.
        ds, px = _cine_ds(rgb=False, bits=16)
        ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
        ds.PixelData = px.astype(">u2").tobytes()
        self.assertEqual(ds.pixel_array.dtype.str, ">u2")
        self.assertEqual(decoded_dtype(ds).str, "<u2" if np.little_endian else ">u2")

        tensor = LoadDicomRaw()("cine.dcm", dataset=ds)
        self.assertEqual(tensor.dtype, torch.uint16)
        np.testing.assert_array_equal(_np(tensor)[0], px)

        meta = {"filename_or_obj": "cine.dcm"}
        out = ScrubDicomMetadatad(keys=["image"], config={"pii_mapping": {}, "tokenization": {"salt": "s"}})(
            {"image": tensor, "image_meta_dict": meta, "image_dicom_dataset": ds})
        scrubbed = out["image_scrubbed_ds"]
        self.assertEqual(scrubbed.file_meta.TransferSyntaxUID, ExplicitVRLittleEndian)
        np.testing.assert_array_equal(scrubbed.pixel_array, px)

    def test_decoded_dtype_without_keeping_a_decode(self):
        ds, _ = _cine_ds(rgb=False, bits=16)
        self.assertEqual(decoded_dtype(ds), np.uint16)
        self.assertIsNone(getattr(ds, "_pixel_array", None))


class TestScrubKeepsTheRedactedArray(unittest.TestCase):

    def _scrub(self, chw, ds, multiframe):
        meta = {"filename_or_obj": "cine.dcm"}
        d = {"image": MetaTensor(torch.as_tensor(chw), meta=dict(meta)), "image_meta_dict": meta}
        if multiframe:
            meta["is_multiframe"] = True
            d["image_dicom_datasets"] = [ds]
        else:
            d["image_dicom_dataset"] = ds
        config = {"pii_mapping": {}, "tokenization": {"salt": "test-salt"}}
        return ScrubDicomMetadatad(keys=["image"], config=config)(d)

    def _check(self, rgb, multiframe, stored_dtype=False):
        ds, px, chw = _cine_dataset(rgb, stored_dtype)
        out = self._scrub(chw, ds, multiframe)
        scrubbed = out["image_scrubbed_ds"]

        # Nothing decoded back, and the source's cached pixels are freed.
        self.assertIsNone(getattr(scrubbed, "_pixel_array", None))
        self.assertIsNone(ds._pixel_array)

        # Same tensor the decode gave before, but it is the input array itself.
        got = _np(out["image"])
        self.assertEqual(got.dtype, np.uint8 if stored_dtype else np.float32)
        self.assertTrue(np.shares_memory(got, chw))
        expected = _to_channel_first(scrubbed.pixel_array.astype(got.dtype), scrubbed, "cine.dcm")
        np.testing.assert_array_equal(got, expected)

        # The source dataset still decodes to its original pixels.
        np.testing.assert_array_equal(ds.pixel_array, px)

    def test_single_file_rgb(self):
        self._check(rgb=True, multiframe=False)

    def test_single_file_grayscale(self):
        self._check(rgb=False, multiframe=False)

    def test_multiframe_mode(self):
        self._check(rgb=True, multiframe=True)

    def test_single_file_stored_dtype(self):
        self._check(rgb=True, multiframe=False, stored_dtype=True)

    def test_multiframe_mode_stored_dtype(self):
        self._check(rgb=True, multiframe=True, stored_dtype=True)

    def test_normalized_input_is_still_rescaled_from_the_dataset(self):
        ds, _, chw = _cine_dataset(rgb=True)
        out = self._scrub(chw / 255.0, ds, multiframe=False)     # [0, 1]: rescaled, so decoded back
        scrubbed = out["image_scrubbed_ds"]
        got = _np(out["image"])
        self.assertFalse(np.shares_memory(got, chw))
        expected = _to_channel_first(scrubbed.pixel_array.astype(np.float32), scrubbed, "cine.dcm")
        np.testing.assert_array_equal(got, expected)


if __name__ == "__main__":
    unittest.main()

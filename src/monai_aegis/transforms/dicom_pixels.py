"""
Decoded DICOM pixels: who holds them, and in which dtype.

The pipeline keeps pixels in the dtype they are stored in (``uint8`` for an
8-bit ultrasound cine loop, ``uint16``/``int16`` for CT/MR) instead of
converting them to float32, which made every volume 4× (8-bit) or 2×
(16-bit) larger. Nothing needs floats: OCR gets its own normalized 8-bit
copy of each keyframe, redaction only writes zeros, and the output is
written back in the stored dtype.

pydicom caches the array ``Dataset.pixel_array`` decodes on the dataset.
The single-file and multi-frame loaders take that array as the pipeline's
volume without a copy and detach it from the dataset (:func:`take_pixels`),
so the dataset holds only its raw ``PixelData`` bytes and the volume has
one owner, which can redact it in place. :func:`decoded_dtype` still says
which dtype the pixels decode to, without decoding them all again.
"""
import numpy as np
import pydicom
import torch
from pydicom import pixels as pydicom_pixels

__all__ = ["as_pixel_tensor", "decoded_dtype", "forget_decoded_pixels", "take_pixels"]


def forget_decoded_pixels(ds: pydicom.Dataset) -> None:
    """Drop the ``pixel_array`` pydicom cached on *ds*; it is decoded again if read.

    This is the reset pydicom itself makes when ``PixelData`` changes.
    """
    if getattr(ds, "_pixel_array", None) is not None:
        ds._pixel_array = None
        ds._pixel_id = {}


def take_pixels(ds: pydicom.Dataset) -> np.ndarray:
    """``ds.pixel_array`` in its stored dtype, detached from *ds*'s cache.

    The caller becomes the array's only holder: no copy is made, and
    changes to it (in-place redaction) never show through ``ds.pixel_array``,
    which decodes the original pixels again if read.
    """
    pixels = ds.pixel_array
    forget_decoded_pixels(ds)
    return pixels


def decoded_dtype(ds: pydicom.Dataset) -> np.dtype:
    """The dtype ``ds.pixel_array`` has, in native byte order, without decoding every frame.

    Uses the cached array when there is one, otherwise decodes only the
    first frame (pydicom picks the dtype from the header, the same way for
    one frame as for all), and falls back to a full decode. Native byte
    order because the scrubbed pixels are written as Explicit VR Little
    Endian: a Big Endian file decodes to ``>u2``, and storing in that
    order would byte-swap every pixel.
    """
    cached = getattr(ds, "_pixel_array", None)
    if isinstance(cached, np.ndarray):
        dtype = cached.dtype
    else:
        try:
            dtype = pydicom_pixels.pixel_array(ds, index=0).dtype
        except Exception:
            dtype = ds.pixel_array.dtype
            forget_decoded_pixels(ds)
    return dtype.newbyteorder("=")


def as_pixel_tensor(pixels: np.ndarray) -> torch.Tensor:
    """``torch.as_tensor(pixels)``: same memory, same dtype.

    Big Endian arrays (pydicom keeps a Big Endian file's byte order) are
    converted to native order first: torch rejects them. Falls back to a
    float32 copy when this torch has no such dtype (``uint16``/``uint32``
    need torch 2.3 or later).
    """
    if not pixels.dtype.isnative:
        pixels = pixels.astype(pixels.dtype.newbyteorder("="))
    try:
        return torch.as_tensor(pixels)
    except TypeError:
        return torch.as_tensor(pixels.astype(np.float32))

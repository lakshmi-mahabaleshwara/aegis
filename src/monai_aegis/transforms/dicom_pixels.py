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
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pydicom
import torch
from pydicom import pixels as pydicom_pixels

from monai_aegis.transforms.exceptions import PixelDataTooLargeError

__all__ = [
    "as_pixel_tensor", "check_pixel_size", "decoded_dtype", "decoded_size",
    "forget_decoded_pixels", "pixel_size_limit", "take_pixels",
]

MB = 1024 * 1024
PIXEL_LIMIT_KEY = "max_decoded_pixel_mb"


def decoded_size(ds: pydicom.Dataset) -> int:
    """Bytes ``ds.pixel_array`` would take, from the header alone (0 if it has no image).

    Rows × Columns × SamplesPerPixel × NumberOfFrames × whole bytes per
    sample, whatever the file's compression: a 54 MB JPEG cine loop that
    decodes to 432 MB counts as 432 MB.
    """
    try:
        rows, columns = int(ds.Rows), int(ds.Columns)
        bits = int(ds.BitsAllocated)
    except (AttributeError, TypeError, ValueError):
        return 0
    samples = _positive_int(getattr(ds, "SamplesPerPixel", 1))
    frames = _positive_int(getattr(ds, "NumberOfFrames", 1))
    return rows * columns * samples * frames * -(-bits // 8)


def _positive_int(value: Any) -> int:
    """*value* as an int, or 1 when it is missing, empty or not positive."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 1
    return number if number > 0 else 1


def pixel_size_limit(config: Optional[Dict[str, Any]]) -> Optional[int]:
    """``runtime.max_decoded_pixel_mb`` in bytes; ``None`` when unset or 0 (no limit).

    Raises:
        ValueError: If the value is not a non-negative number.
    """
    value = ((config or {}).get("runtime") or {}).get(PIXEL_LIMIT_KEY)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"Config value must be a non-negative number: runtime.{PIXEL_LIMIT_KEY}")
    return int(value * MB) or None


def check_pixel_size(
    datasets: Sequence[pydicom.Dataset],
    limit: Optional[int],
    uri: str,
    transform: str,
) -> None:
    """Raise if the decoded pixel data of *datasets* together is above *limit* bytes.

    Raises:
        PixelDataTooLargeError: The message gives the size, the image
            layout and the setting to raise.
    """
    if limit is None or not datasets:
        return
    size = sum(decoded_size(ds) for ds in datasets)
    if size <= limit:
        return
    first = datasets[0]
    frames = _positive_int(getattr(first, "NumberOfFrames", 1))
    layout = (f"{getattr(first, 'Rows', '?')}x{getattr(first, 'Columns', '?')}"
              f"x{_positive_int(getattr(first, 'SamplesPerPixel', 1))}, "
              f"{getattr(first, 'BitsAllocated', '?')}-bit")
    what = (f"{len(datasets):,} files of {layout}" if len(datasets) > 1
            else f"{frames:,} frame{'s' if frames != 1 else ''} of {layout}")
    raise PixelDataTooLargeError(
        f"Decoded pixel data is {_megabytes(size)} ({what}), above "
        f"runtime.{PIXEL_LIMIT_KEY} ({_megabytes(limit)}); not processed. "
        f"Raise the limit to process it",
        uri=uri,
        transform=transform,
    )


def _megabytes(size: int) -> str:
    """*size* bytes in MB: whole MB from 10 up, else up to two decimals (0.5 MB, not 0 MB)."""
    value = size / MB
    text = f"{value:,.0f}" if value >= 10 else f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{text} MB"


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

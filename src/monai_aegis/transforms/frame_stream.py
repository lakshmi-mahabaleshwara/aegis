"""
Multi-frame DICOMs (cine loops) read, redacted and written one frame at a time.

Decoded whole, a cine loop's memory grew with its length: a 2.6 GB loop
(1,800 frames of 600x800 RGB) peaked 4.7 GB above a 10-frame loop of the
same frames. With ``runtime.stream_multiframe`` the pipeline instead keeps a
:class:`MultiFrameSource` where the volume tensor would be:

1. ``LoadDicomRawd`` reads the file's header only (:func:`read_multiframe_header`).
2. ``RedactPixelPHId`` decodes the keyframes for OCR, then reads every frame
   once to find the redacted frames' value range and the changed pixels.
3. ``ScrubDicomMetadatad`` sets Pixel Data to a :class:`FrameStream`.
4. ``SaveDicom``'s ``pydicom.dcmwrite`` reads that stream, which decodes,
   redacts and encodes one frame at a time.

Memory then does not grow with the length (that 2.6 GB loop: 0.2 GB above
the 10-frame one), and the file written is byte for byte the one the
in-memory path writes. A compressed file's encapsulated pixel data is still
read once, at its compressed size, when the header is read. A file this module cannot
reproduce exactly (another dtype or layout, or a value it cannot read
without loading the pixels) is loaded whole instead, as before.
"""
import contextlib
import io
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

import numpy as np
import pydicom
import torch
from monai.data import MetaTensor
from pydicom.dataelem import RawDataElement
from pydicom.pixels import iter_pixels

__all__ = ["FrameStream", "MultiFrameSource", "read_multiframe_header"]

PIXEL_DATA_TAG = 0x7FE00010
_UNDEFINED_LENGTH = 0xFFFFFFFF
# Values longer than this are skipped (not read) when a header is read: in
# practice only native Pixel Data. Encapsulated (compressed) Pixel Data has
# no defined length and is read, at its compressed size, then dropped.
HEADER_DEFER_BYTES = 64 * 1024 * 1024
# The dtypes inject_pixel_data stores as they are: the frames are written
# as decoded, exactly as the in-memory path writes the whole volume.
STREAMED_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.int16))
_STREAMED_BITS = (8, 16)
_STREAMED_SAMPLES = (1, 3)
# inject_pixel_data reads a (D, H, W) array whose last axis is 3 or 4 as
# single-frame colour (dropping a 4th "alpha" column): keep such
# grayscale files on the in-memory path so their output stays identical.
_COLOUR_LIKE_WIDTHS = (3, 4)


def _open(uri: str, fs: Any) -> io.IOBase:
    return fs.open_read(uri) if fs is not None else open(uri, "rb")


def _is_streamable_header(ds: pydicom.Dataset) -> bool:
    try:
        frames, samples, bits = int(ds.NumberOfFrames), int(ds.SamplesPerPixel), int(ds.BitsAllocated)
        columns = int(ds.Columns)
        int(ds.Rows)
    except (AttributeError, TypeError, ValueError):
        return False
    if samples == 1 and columns in _COLOUR_LIKE_WIDTHS:
        return False
    return frames > 1 and samples in _STREAMED_SAMPLES and bits in _STREAMED_BITS


def _has_deferred_value(ds: pydicom.Dataset) -> bool:
    """True if any element (nested ones too) was skipped rather than read."""
    for elem in ds._dict.values():
        if isinstance(elem, RawDataElement):
            if elem.value is None and elem.length not in (0, _UNDEFINED_LENGTH):
                return True
        elif elem.VR == "SQ" and any(_has_deferred_value(item) for item in elem.value):
            return True
    return False


def read_multiframe_header(uri: str, fs: Any = None) -> Optional[Tuple[pydicom.Dataset, str]]:
    """A multi-frame file's dataset without its Pixel Data, and that element's VR.

    Everything but the Pixel Data value is read, including any elements
    stored after it, so the header written is the one the in-memory path
    writes. ``None`` when the file is not a multi-frame image this module
    streams or cannot be read this way: the caller then loads it whole.
    """
    try:
        with _open(uri, fs) as f:
            # A cheap first look, stopping before the pixel data.
            if not _is_streamable_header(pydicom.dcmread(f, stop_before_pixels=True)):
                return None
            f.seek(0)
            ds = pydicom.dcmread(f, defer_size=HEADER_DEFER_BYTES)
    except Exception:
        return None
    ds.buffer = None                         # the file is closed: keep the dataset picklable
    pixel = ds._dict.get(PIXEL_DATA_TAG)
    if pixel is None:
        return None
    # An explicit-VR file states it; for implicit VR, pydicom resolves
    # 'OB or OW' from BitsAllocated when the element is read, so do the same.
    vr = pixel.VR if pixel.VR in ("OB", "OW") else ("OW" if int(ds.BitsAllocated) > 8 else "OB")
    del ds[PIXEL_DATA_TAG]
    if _has_deferred_value(ds):
        return None
    return ds, str(vr)


class MultiFrameSource:
    """The pixels of a multi-frame file, decoded from it one frame at a time.

    Stands in for the ``(C, D, H, W)`` volume tensor in the pipeline data
    dict: it has its ``shape``, ``ndim`` and ``meta``. Once redacted
    (:meth:`with_redaction`), each frame read has the redaction applied.
    ``np.asarray(source)`` still gives the whole redacted volume, in memory,
    for a caller that wants it.
    """

    ndim = 4

    def __init__(
        self,
        uri: str,
        fs: Any,
        frames: int,
        rows: int,
        columns: int,
        samples: int,
        dtype: np.dtype,
        pixel_vr: str,
        meta: Dict[str, Any],
        region: Optional[np.ndarray] = None,
        value_range: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.uri = uri
        self.fs = fs
        self.frames = frames
        self.rows = rows
        self.columns = columns
        self.samples = samples
        self.dtype = np.dtype(dtype)
        self.pixel_vr = pixel_vr
        self.meta = meta
        self.region = region
        self.value_range = value_range

    @classmethod
    def open(cls, uri: str, fs: Any, ds: pydicom.Dataset, pixel_vr: str) -> Optional["MultiFrameSource"]:
        """A source for the file whose header is *ds* (from :func:`read_multiframe_header`).

        ``None`` if its first frame does not decode, or decodes to a shape
        or dtype other than the header's and the streamed ones.
        """
        frames, rows, columns = int(ds.NumberOfFrames), int(ds.Rows), int(ds.Columns)
        samples = int(ds.SamplesPerPixel)
        try:
            with _open(uri, fs) as f, contextlib.closing(iter_pixels(f, indices=[0])) as decoded:
                first = next(decoded)
        except Exception:
            return None
        dtype = first.dtype.newbyteorder("=")
        expected = (rows, columns) if samples == 1 else (rows, columns, samples)
        if first.shape != expected or dtype not in STREAMED_DTYPES:
            return None
        # As LoadDicomRaw builds it: MetaTensor adds its default keys.
        meta = MetaTensor(torch.zeros(0), meta={
            'filename_or_obj': uri,
            'spatial_shape': (frames, rows, columns),
            'original_channel_dim': 0,
            'modality': getattr(ds, 'Modality', ''),
            'patient_id': getattr(ds, 'PatientID', ''),
            'study_date': getattr(ds, 'StudyDate', ''),
        }).meta
        return cls(uri, fs, frames, rows, columns, samples, dtype, pixel_vr, meta)

    # -- layout -------------------------------------------------------------

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        """Channel-first, as the volume tensor: ``(C, D, H, W)``."""
        return (self.samples, self.frames, self.rows, self.columns)

    @property
    def frame_shape(self) -> Tuple[int, ...]:
        """One frame as pydicom decodes it: ``(H, W)`` or ``(H, W, 3)``."""
        return (self.rows, self.columns) if self.samples == 1 else (self.rows, self.columns, self.samples)

    @property
    def dicom_shape(self) -> Tuple[int, ...]:
        """The whole volume as pydicom decodes it: ``(D, H, W)`` or ``(D, H, W, 3)``."""
        return (self.frames,) + self.frame_shape

    @property
    def frame_bytes(self) -> int:
        return self.rows * self.columns * self.samples * self.dtype.itemsize

    # -- reading ------------------------------------------------------------

    def iter_frames(self, indices: Optional[Iterable[int]] = None) -> Iterator[np.ndarray]:
        """Decode frames (all, or *indices* in that order), unredacted.

        Each is ``frame_shape``, writeable, in native byte order.

        Raises:
            ValueError: If a frame does not match the first one's layout.
        """
        with _open(self.uri, self.fs) as f, contextlib.closing(iter_pixels(f, indices=indices)) as decoded:
            for frame in decoded:
                if frame.shape != self.frame_shape or frame.dtype.newbyteorder("=") != self.dtype:
                    raise ValueError(
                        f"Frame decodes to {frame.shape} {frame.dtype}, "
                        f"not {self.frame_shape} {self.dtype}"
                    )
                if not frame.dtype.isnative:
                    frame = frame.astype(self.dtype)
                elif not frame.flags.writeable:
                    frame = frame.copy()
                yield frame

    def redact(self, frame: np.ndarray) -> np.ndarray:
        """Zero this source's redaction region on *frame*, in place, on every channel."""
        if self.region is not None:
            frame[self.region] = 0
        return frame

    def keyframes(self) -> "_Keyframes":
        """The frames as ``(T, C, H, W)`` for keyframe OCR, decoding only those read."""
        return _Keyframes(self)

    def with_redaction(self, region: np.ndarray, value_range: Tuple[int, int]) -> "MultiFrameSource":
        """This source with *region* zeroed on every frame; *value_range* is the redacted frames' (min, max)."""
        return MultiFrameSource(
            self.uri, self.fs, self.frames, self.rows, self.columns, self.samples,
            self.dtype, self.pixel_vr, self.meta, region=region, value_range=value_range,
        )

    def iter_redacted_bytes(self, start: int = 0) -> Iterator[bytes]:
        """Each redacted frame from *start* on, encoded as the in-memory path stores it (little-endian, row-major)."""
        for frame in self.iter_frames(indices=range(start, self.frames)):
            self.redact(frame)
            yield np.ascontiguousarray(frame, dtype=frame.dtype.newbyteorder("<")).tobytes()

    def open_stream(self) -> "FrameStream":
        """The redacted frames as a Pixel Data value ``pydicom.dcmwrite`` can write."""
        return FrameStream(self)

    def to_array(self) -> np.ndarray:
        """The whole redacted volume, ``(C, D, H, W)``, in memory."""
        volume = np.empty(self.shape, dtype=self.dtype)
        count = 0
        for i, frame in enumerate(self.iter_frames()):
            self.redact(frame)
            volume[:, i] = frame if self.samples == 1 else np.moveaxis(frame, -1, 0)
            count += 1
        if count != self.frames:
            raise ValueError(f"The file has {count} frames, not {self.frames}")
        return volume

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        volume = self.to_array()
        return volume if dtype is None else volume.astype(dtype, copy=False)


class _Keyframes:
    """A source's frames as ``(T, C, H, W)``: ``frames[i]`` decodes frame ``i`` alone.

    :meth:`prefetch` (called by ``RedactPixelPHI.detect_frames`` with the
    keyframe indices) decodes them with one pass over the file instead.
    """

    def __init__(self, source: MultiFrameSource) -> None:
        self._source = source
        self.shape = (source.frames, source.samples, source.rows, source.columns)
        self._decoded: Optional[Iterator[np.ndarray]] = None
        self._order: Iterator[int] = iter(())

    def prefetch(self, indices: Iterable[int]) -> None:
        self.close()
        indices = list(indices)
        self._order = iter(indices)
        self._decoded = self._source.iter_frames(indices=indices)

    def __getitem__(self, index: int) -> np.ndarray:
        if self._decoded is not None:
            if next(self._order, None) == index:
                return self._channel_first(next(self._decoded))
            self.close()                    # read out of order: decode each one alone
        with contextlib.closing(self._source.iter_frames(indices=[index])) as decoded:
            return self._channel_first(next(decoded))

    @staticmethod
    def _channel_first(frame: np.ndarray) -> np.ndarray:
        return frame[np.newaxis] if frame.ndim == 2 else np.moveaxis(frame, -1, 0)

    def close(self) -> None:
        if self._decoded is not None:
            self._decoded.close()
            self._decoded = None
        self._order = iter(())

    def __enter__(self) -> "_Keyframes":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class FrameStream(io.BufferedIOBase):
    """A source's redacted frames as one readable, seekable byte stream.

    The Pixel Data value ``pydicom.dcmwrite`` writes: it reads the stream's
    length, then the stream in chunks, and each frame is decoded, redacted
    and encoded only when the chunk reaches it. The length is padded to an
    even number of bytes, with the 0x00 pydicom appends to an odd ``bytes``
    value (it writes a buffered value's length before padding, so an odd
    one would not match the bytes written).

    Pickles as a new stream over the same source, at position 0.
    """

    def __init__(self, source: MultiFrameSource) -> None:
        super().__init__()
        self._source = source
        self._frame_bytes = source.frame_bytes
        self._data_bytes = self._frame_bytes * source.frames
        self._length = self._data_bytes + self._data_bytes % 2
        self._pos = 0
        self._frames: Optional[Iterator[bytes]] = None
        self._next = 0                              # index of the frame self._frames yields next
        self._current: Tuple[int, bytes] = (-1, b"")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on closed stream")

    def tell(self) -> int:
        self._check_open()
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._check_open()
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self._length + offset
        else:
            raise ValueError(f"Invalid whence ({whence})")
        if pos < 0:
            raise ValueError(f"Negative seek position {pos}")
        self._pos = pos
        return pos

    def read(self, size: Optional[int] = -1) -> bytes:
        self._check_open()
        if size is None or size < 0:
            size = max(self._length - self._pos, 0)
        chunks = []
        while size > 0 and self._pos < self._length:
            if self._pos >= self._data_bytes:            # the padding byte
                n = min(size, self._length - self._pos)
                chunks.append(b"\x00" * n)
            else:
                index, offset = divmod(self._pos, self._frame_bytes)
                n = min(size, self._frame_bytes - offset)
                chunks.append(memoryview(self._frame(index))[offset:offset + n])
            self._pos += n
            size -= n
        return b"".join(chunks)

    def read1(self, size: Optional[int] = -1) -> bytes:
        return self.read(size)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def _frame(self, index: int) -> bytes:
        if self._current[0] == index:
            return self._current[1]
        if self._frames is None or index < self._next:
            self._release_frames()
            self._frames = self._source.iter_redacted_bytes(start=index)
            self._next = index
        while self._next <= index:
            try:
                data = next(self._frames)
            except StopIteration:
                raise ValueError(
                    f"The file has {self._next} frames, not {self._source.frames}"
                ) from None
            self._next += 1
        self._current = (index, data)
        return data

    def _release_frames(self) -> None:
        if self._frames is not None:
            self._frames.close()
            self._frames = None

    def release(self) -> None:
        """Close the source file and drop the cached frame; the stream can still be read again."""
        self._release_frames()
        self._current = (-1, b"")

    def close(self) -> None:
        self.release()
        super().close()

    def __reduce__(self) -> Tuple[Any, Tuple[Any, ...]]:
        return (type(self), (self._source,))

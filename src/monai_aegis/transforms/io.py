"""
MONAI Aegis I/O Transforms — LoadDicomRaw / LoadDicomRawd / SaveDicom / SaveDicomd

Load DICOM/JPEG without spatial transforms and save scrubbed DICOMs.

This module contains the **Ingestion** and **Persistence** zones of the
pipeline.  All loads are thread-safe; all saves are marked ``ThreadUnsafe``
so MONAI routes them to the main thread in multi-worker DataLoaders.

Raises:
    DicomLoadError: When a DICOM file cannot be read or parsed.
    ImageLoadError: When a standard image (JPEG/PNG) cannot be opened.
    DicomSaveError: When a scrubbed dataset cannot be written to disk.
"""
import io as _io
import os
import numpy as np
import pydicom
import torch
import logging
from typing import Dict, Hashable, Mapping, Any, Optional, Sequence, TYPE_CHECKING, Union

from monai_aegis.config.storage import AegisFileSystem
from PIL import Image
from monai.config import KeysCollection
from monai.transforms import Transform, MapTransform, ThreadUnsafe
from monai.data import MetaTensor
from monai.utils.enums import TransformBackends

from monai_aegis.transforms.exceptions import (
    DicomLoadError, ImageLoadError, DicomSaveError
)
from monai_aegis.transforms import context_keys as ckeys
from monai_aegis.transforms.context_keys import ck
from monai_aegis.transforms.dicom_pixels import (
    as_pixel_tensor,
    check_pixel_size,
    pixel_size_limit,
    take_pixels,
)
from monai_aegis.transforms.frame_stream import FrameStream, MultiFrameSource, read_multiframe_header

__all__ = [
    "LoadDicomRaw", "LoadDicomRawd", "SaveDicom", "SaveDicomd",
    "LoadImage", "LoadImaged", "SaveImage", "SaveImaged",
    "read_dicom",
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Load Transforms (Thread-safe)
# ---------------------------------------------------------------------------

def read_dicom(uri: str, fs: Optional['AegisFileSystem'] = None) -> pydicom.FileDataset:
    """Read a whole DICOM file, through *fs* when one is given.

    pydicom keeps any file object other than ``open()``'s in ``ds.buffer``,
    for deferred reads, which Aegis never uses. Through fsspec that object
    is closed once read, and it had two effects:

    * a local file cannot be pickled, so a DataLoader worker could not hand
      the dataset back and the main process waited for it forever;
    * a cloud file (S3, GCS, Azure) pickles by reopening itself, so every
      copy of the dataset opened the remote object again and left it open.

    Clearing it leaves the dataset as one read from a path would be.

    Args:
        uri: Path or URI of the file.
        fs: Filesystem to read through; ``None`` reads *uri* as a local path.

    Returns:
        The dataset, pixel data included.
    """
    if fs is None:
        return pydicom.dcmread(uri)
    with fs.open_read(uri) as f:
        ds = pydicom.dcmread(f)
    ds.buffer = None
    return ds


def _to_channel_first(pixel_array: np.ndarray, ds: pydicom.Dataset, uri: str) -> np.ndarray:
    """Convert pydicom's ``pixel_array`` layout to channel-first.

    pydicom returns, for ``F`` frames and ``S`` samples per pixel::

        (H, W)          F == 1, S == 1   ->  (1, H, W)
        (H, W, 3)       F == 1, S == 3   ->  (3, H, W)
        (F, H, W)       F >  1, S == 1   ->  (1, F, H, W)
        (F, H, W, 3)    F >  1, S == 3   ->  (3, F, H, W)

    A 3-D array is ambiguous by shape alone (single-frame colour vs.
    multi-frame monochrome), so ``SamplesPerPixel`` decides, as it does
    inside pydicom. Multi-frame files come out as ``(C, D, H, W)`` volumes,
    the layout :py:class:`RedactPixelPHI` treats as frames — so every frame
    is covered by keyframe OCR and the union mask.

    Raises:
        DicomLoadError: For any other layout. Failing closed matters here:
            a mis-shaped volume is read along the wrong axes, OCR never
            sees a real frame, and burnt-in PHI passes through unredacted.
    """
    samples = int(getattr(ds, 'SamplesPerPixel', 1) or 1)
    if pixel_array.ndim == 2:
        return pixel_array[np.newaxis, ...]                       # (1, H, W)
    if pixel_array.ndim == 3 and samples == 1:
        return pixel_array[np.newaxis, ...]                       # (1, F, H, W)
    if pixel_array.ndim == 3 and pixel_array.shape[-1] == 3:
        return np.transpose(pixel_array, (2, 0, 1))               # (3, H, W)
    if pixel_array.ndim == 4 and pixel_array.shape[-1] == 3:
        return np.transpose(pixel_array, (3, 0, 1, 2))            # (3, F, H, W)
    raise DicomLoadError(
        f"Unsupported pixel layout {tuple(pixel_array.shape)} "
        f"(SamplesPerPixel={samples}, NumberOfFrames={getattr(ds, 'NumberOfFrames', 1)})",
        uri=uri,
        transform="LoadDicomRaw",
    )


class LoadDicomRaw(Transform):
    """
    Array transform: Load a DICOM file without spatial transforms.

    Preserves original pixel orientation and returns a MetaTensor with metadata.
    Unlike MONAI's ``LoadImage``, this avoids affine transforms that can
    rotate burned-in text away from OCR detection.

    .. note::
        This transform handles **DICOM files** of any extension
        (including extensionless hospital exports).
        For JPEG/PNG images, use :py:class:`LoadImage` instead.

    Returns:
        MetaTensor in channel-first format: ``(C, H, W)`` for a single
        frame, ``(C, D, H, W)`` for a multi-frame file (e.g. an ultrasound
        cine loop), in the dtype the pixels are stored in (see
        :mod:`monai_aegis.transforms.dicom_pixels`). The decoded array is
        detached from the dataset's ``pixel_array`` cache, not copied.

    Raises:
        DicomLoadError: If the DICOM file is corrupted, unreadable,
            missing pixel data, or has an unsupported pixel layout.
    """

    backend = [TransformBackends.NUMPY]

    def __call__(
        self,
        uri: str,
        dataset: Optional[pydicom.Dataset] = None,
        fs: Optional['AegisFileSystem'] = None,
    ) -> MetaTensor:
        """Load a single file and return a channel-first MetaTensor.

        Args:
            uri: Absolute or relative path to the ``.dcm`` file.
            dataset: Pre-loaded pydicom Dataset (skips ``dcmread`` if provided).
            fs: Optional :py:class:`AegisFileSystem` for cloud-native I/O.

        Returns:
            MetaTensor with shape ``(C, H, W)`` — or ``(C, D, H, W)`` for a
            multi-frame file — and enriched ``.meta`` dict.

        Raises:
            DicomLoadError: If the file cannot be parsed or its pixel
                layout is unsupported.
        """
        uri = str(uri)

        # Content-driven: try DICOM load first (handles extensionless files)
        ds = None
        if dataset is not None:
            ds = dataset
        else:
            try:
                ds = read_dicom(uri, fs if fs is not None else AegisFileSystem())
            except Exception:
                ds = None

        if ds is not None:
            try:
                pixel_array = take_pixels(ds)
            except Exception as e:
                raise DicomLoadError(
                    f"Failed to read DICOM pixel data: {e}",
                    uri=uri,
                    transform="LoadDicomRaw",
                ) from e

            pixel_array = _to_channel_first(pixel_array, ds, uri)

            meta = {
                'filename_or_obj': uri,
                'spatial_shape': pixel_array.shape[1:],
                'original_channel_dim': 0,
                'modality': getattr(ds, 'Modality', ''),
                'patient_id': getattr(ds, 'PatientID', ''),
                'study_date': getattr(ds, 'StudyDate', ''),
            }
            return MetaTensor(as_pixel_tensor(pixel_array), meta=meta)


class LoadDicomRawd(MapTransform):
    """
    Dictionary transform: Load DICOM/JPEG without spatial transforms.

    Dictionary-based wrapper of :py:class:`LoadDicomRaw`.
    Thread-safe — stateless file reading only.

    Args:
        keys: Keys whose values are file paths to load.
        allow_missing_keys: If True, skip missing keys instead of raising.

    Example::

        transform = LoadDicomRawd(keys=["image"])
        data = transform({"image": "/path/to/file.dcm"})
    """

    def __init__(
        self,
        keys: KeysCollection,
        config: Dict[str, Any] = None,
        input_dir: str = "",
        allow_missing_keys: bool = False,
        fs: Optional['AegisFileSystem'] = None,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.transform = LoadDicomRaw()
        self.fs = fs
        self.input_dir = input_dir
        # runtime.max_decoded_pixel_mb; None (no limit) without a config.
        self.max_pixel_bytes = pixel_size_limit(config)
        # runtime.stream_multiframe: read cine loops a frame at a time
        # (see frame_stream); off without a config that turns it on.
        from monai_aegis.config.config_loader import as_bool
        self.stream_multiframe = as_bool(((config or {}).get('runtime') or {}).get('stream_multiframe'))
        from monai_aegis.transforms.utility import AegisIdentityManager
        self.identity_manager = AegisIdentityManager.from_config(config) if config else None

    def __call__(self, data: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Load each keyed file path into a MetaTensor.

        Side-effects written to the data dict per key:
            - ``{key}`` — the loaded MetaTensor ``(C, H, W)``, or
              ``(C, D, H, W)`` for a multi-frame file.
            - ``{key}_meta_dict`` — live reference to ``MetaTensor.meta``.
            - ``{key}_dicom_dataset`` — cached ``pydicom.Dataset`` (DICOM only).

        Args:
            data: Input dictionary mapping keys to file paths.

        Returns:
            Updated dictionary with loaded tensors and metadata.

        Raises:
            DicomLoadError: If any DICOM file cannot be read.
            ImageLoadError: If any standard image file cannot be read.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            uri = str(d[key])
            try:
                if self.stream_multiframe and self._load_streamed(d, key, uri):
                    continue

                ds = None
                
                # Content-driven: try DICOM load first (handles extensionless files)
                try:
                    ds = read_dicom(uri, self.fs)
                except Exception:
                    ds = None  # Not a DICOM — fall through to image loading

                if ds is not None:
                    # From the header, before any pixels are decoded.
                    check_pixel_size([ds], self.max_pixel_bytes, uri, "LoadDicomRawd")
                    d[ck(key, ckeys.DICOM_DATASET)] = ds

                from monai_aegis.transforms.utility import resolve_target_token
                target_token = resolve_target_token(
                    uri=uri,
                    identity_manager=self.identity_manager,
                    input_dir=self.input_dir,
                    fs=self.fs,
                )

                meta_tensor = self.transform(uri, dataset=ds, fs=self.fs)
                if meta_tensor is None:
                    raise DicomLoadError(
                        "File is not a readable DICOM (no dataset could be parsed)",
                        uri=uri,
                        transform="LoadDicomRawd",
                    )
                d[key] = meta_tensor
                d[ck(key, ckeys.TARGET_TOKEN)] = target_token

                # Alias MetaTensor.meta → {key}_meta_dict for backward compatibility.
                d[ck(key, ckeys.META_DICT)] = meta_tensor.meta
            except (DicomLoadError, ImageLoadError):
                raise
            except Exception as e:
                raise DicomLoadError(
                    f"Unexpected error loading file: {e}",
                    uri=uri,
                    transform="LoadDicomRawd",
                ) from e
        return d

    def _load_streamed(self, d: Dict[Hashable, Any], key: Hashable, uri: str) -> bool:
        """Put *uri* in *d* as a :class:`MultiFrameSource`, if it is a cine loop that can be streamed.

        Writes the same keys as a whole load, with the source in place of
        the volume tensor. Returns False (nothing written) for any other
        file, which is then loaded whole.

        Raises:
            PixelDataTooLargeError: Above ``runtime.max_decoded_pixel_mb``.
        """
        header = read_multiframe_header(uri, self.fs)
        if header is None:
            return False
        ds, pixel_vr = header
        check_pixel_size([ds], self.max_pixel_bytes, uri, "LoadDicomRawd")
        source = MultiFrameSource.open(uri, self.fs, ds, pixel_vr)
        if source is None:
            return False

        from monai_aegis.transforms.utility import resolve_target_token
        target_token = resolve_target_token(
            uri=uri,
            identity_manager=self.identity_manager,
            input_dir=self.input_dir,
            fs=self.fs,
        )
        d[ck(key, ckeys.DICOM_DATASET)] = ds
        d[key] = source
        d[ck(key, ckeys.TARGET_TOKEN)] = target_token
        d[ck(key, ckeys.META_DICT)] = source.meta
        return True


# ---------------------------------------------------------------------------
# Save Transforms (ThreadUnsafe — file I/O)
# ---------------------------------------------------------------------------

class SaveDicom(Transform):
    """
    Array transform: Save a scrubbed pydicom Dataset to disk.

    This is the dedicated I/O transform for writing de-identified DICOMs.
    Separated from metadata scrubbing to keep transforms pure and thread-safe.

    Marked as ``ThreadUnsafe`` because it performs file I/O.

    Args:
        output_dir: Directory to write scrubbed DICOM files.

    Example::

        saver = SaveDicom(output_dir="./output")
        saver(dataset=scrubbed_ds, uri="/path/to/original.dcm")
    """

    def __init__(self, output_dir: str, input_dir: str = "", fs: Optional['AegisFileSystem'] = None):
        super().__init__()
        self.output_dir = output_dir
        self.input_dir = input_dir
        self.fs = fs
        if fs is not None:
            fs.makedirs(output_dir)
        else:
            os.makedirs(self.output_dir, exist_ok=True)

    def __call__(self, dataset: pydicom.Dataset, uri: str, target_token: Optional[str] = None) -> str:
        """
        Args:
            dataset: Scrubbed pydicom Dataset to save.
            uri: Original uri (used to derive output filename).
            target_token: Optional identity token to replace the parent folder.

        Returns:
            Path to the saved file.
        """
        from monai_aegis.transforms.utility import build_output_path
        out_path = build_output_path(
            uri=uri,
            output_dir=self.output_dir,
            input_dir=self.input_dir,
            target_token=target_token,
            is_cloud=self.fs is not None and self.fs.protocol != 'file'
        )

        pixel_stream = dataset.get('PixelData', None)
        if isinstance(pixel_stream, FrameStream):
            self._write_streamed(dataset, out_path, pixel_stream)
            logger.info(f"Saved scrubbed DICOM to {out_path}")
            return out_path

        # dcmwrite, not save_as: save_as refuses to write a Big Endian file in
        # the Little Endian syntax the scrub gives it; dcmwrite re-encodes it.
        try:
            if self.fs is not None:
                self.fs.makedirs(self.fs.dirname(out_path))
                with self.fs.open_write(out_path) as f:
                    pydicom.dcmwrite(f, dataset)
            else:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                pydicom.dcmwrite(out_path, dataset)
        except Exception as e:
            raise DicomSaveError(
                f"Failed to save scrubbed DICOM: {e}",
                uri=out_path,
                transform="SaveDicom",
            ) from e
        logger.info(f"Saved scrubbed DICOM to {out_path}")
        return out_path

    def _write_streamed(self, dataset: pydicom.Dataset, out_path: str, stream: FrameStream) -> None:
        """Write a dataset whose Pixel Data is a cine loop streamed from its file.

        Frames are decoded while the file is written, so a frame that fails
        to decode fails the write part way: the partial file is removed.
        The source file is released either way.

        Raises:
            DicomSaveError: If the file cannot be written.
        """
        opened = False
        try:
            if self.fs is not None:
                self.fs.makedirs(self.fs.dirname(out_path))
                with self.fs.open_write(out_path) as f:
                    opened = True
                    pydicom.dcmwrite(f, dataset)
            else:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "wb") as f:
                    opened = True
                    pydicom.dcmwrite(f, dataset)
        except Exception as e:
            if opened:
                self._remove_partial(out_path)
            raise DicomSaveError(
                f"Failed to save scrubbed DICOM: {e}",
                uri=out_path,
                transform="SaveDicom",
            ) from e
        finally:
            stream.release()

    def _remove_partial(self, out_path: str) -> None:
        try:
            if self.fs is not None:
                self.fs.remove(out_path)
            elif os.path.exists(out_path):
                os.remove(out_path)
        except Exception:
            logger.warning("Could not remove the partial output %s", out_path, exc_info=True)


class SaveDicomd(MapTransform, ThreadUnsafe):
    """
    Dictionary transform: Save scrubbed DICOM datasets to disk.

    Picks up ``{key}_scrubbed_ds`` from the data dict (written by
    :py:class:`ScrubDicomMetadatad`) and saves it to ``output_dir``.

    Marked as ``ThreadUnsafe`` because it performs file I/O.
    This is the ONLY transform in the pipeline that writes to disk,
    following MONAI's pattern of separating I/O from computation.

    Args:
        keys: Keys of the data dictionary to process.
        output_dir: Directory to write scrubbed DICOM files.
        allow_missing_keys: If True, skip missing keys instead of raising.

    Example::

        pipeline = Compose([
            LoadDicomRawd(keys=["image"]),
            RedactPixelPHId(keys=["image"], config=config),
            ScrubDicomMetadatad(keys=["image"], config=config),
            SaveDicomd(keys=["image"], output_dir="./output"),  # I/O last
        ])
    """

    def __init__(
        self,
        keys: KeysCollection,
        output_dir: str,
        input_dir: str = "",
        allow_missing_keys: bool = False,
        fs: Optional['AegisFileSystem'] = None,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.saver = SaveDicom(output_dir=output_dir, input_dir=input_dir, fs=fs)

    def __call__(self, data: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Save scrubbed DICOM datasets found in the data dict.

        Looks for ``{key}_scrubbed_ds`` entries written by
        :py:class:`ScrubDicomMetadatad`. Non-DICOM keys (no cached DICOM
        dataset) are skipped; a DICOM item that was loaded but never
        scrubbed raises — un-de-identified data must never be silently
        dropped from the audit trail.

        Args:
            data: Pipeline data dictionary.

        Returns:
            The data dictionary (unmodified — saving is a side-effect).

        Raises:
            DicomSaveError: If the scrub stage did not run for a loaded
                DICOM, or the output file cannot be written.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            scrubbed_ds = d.get(ck(key, ckeys.SCRUBBED_DS))
            if scrubbed_ds is None:
                if ck(key, ckeys.DICOM_DATASET) in d or ck(key, ckeys.DICOM_DATASETS) in d:
                    raise DicomSaveError(
                        "No scrubbed dataset in pipeline data for a loaded DICOM "
                        "— was ScrubDicomMetadatad run before SaveDicomd?",
                        uri=str(d.get(ck(key, ckeys.META_DICT), {}).get('filename_or_obj', '')),
                        transform="SaveDicomd",
                    )
                continue  # non-DICOM item — nothing for this saver to do

            # Get original uri for output filename
            meta = d.get(ck(key, ckeys.META_DICT), {})
            fpath = meta.get('filename_or_obj')
            if isinstance(fpath, list):
                fpath = fpath[0]
            if not fpath:
                continue

            try:
                out_path = self.saver(dataset=scrubbed_ds, uri=fpath, target_token=d.get(ck(key, ckeys.TARGET_TOKEN)))
                d[ck(key, ckeys.SAVED_PATH)] = out_path
            except DicomSaveError:
                raise
            except Exception as e:
                raise DicomSaveError(
                    f"Unexpected error saving DICOM: {e}",
                    uri=str(fpath),
                    transform="SaveDicomd",
                ) from e

        return d


# ---------------------------------------------------------------------------
# Image-only Load / Save Transforms
# ---------------------------------------------------------------------------

class LoadImage(Transform):
    """Array transform: Load a standard image (JPEG/PNG) without spatial transforms.

    Returns a MetaTensor in channel-first ``(C, H, W)`` format.

    .. note::
        This transform handles **standard images only** (``.jpg``, ``.jpeg``,
        ``.png``).  For DICOM files, use :py:class:`LoadDicomRaw` instead.

    Raises:
        ImageLoadError: If the file cannot be opened or decoded.
    """

    backend = [TransformBackends.NUMPY]

    def __call__(
        self,
        uri: str,
        fs: Optional['AegisFileSystem'] = None,
    ) -> MetaTensor:
        """Load a single image file and return a channel-first MetaTensor.

        Args:
            uri: Path to ``.jpg``, ``.jpeg``, or ``.png`` file.
            fs: Optional :py:class:`AegisFileSystem` for cloud I/O.

        Returns:
            MetaTensor with shape ``(C, H, W)`` and metadata.

        Raises:
            ImageLoadError: If the image cannot be read.
        """
        uri = str(uri)
        try:
            if fs is not None:
                with fs.open_read(uri) as f:
                    img = Image.open(f)
                    img.load()
            else:
                img = Image.open(uri)
            pixel_array = np.array(img).astype(np.float32)
        except Exception as e:
            raise ImageLoadError(
                f"Failed to read image: {e}",
                uri=uri,
                transform="LoadImage",
            ) from e

        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]       # (1, H, W)
        elif pixel_array.ndim == 3 and pixel_array.shape[-1] in [3, 4]:
            pixel_array = np.transpose(pixel_array[:, :, :3], (2, 0, 1))  # (3, H, W)

        meta = {
            'filename_or_obj': uri,
            'spatial_shape': pixel_array.shape[1:],
            'original_channel_dim': 0,
        }
        return MetaTensor(torch.as_tensor(pixel_array), meta=meta)


class LoadImaged(MapTransform):
    """Dictionary transform: Load standard images (JPEG/PNG).

    Dictionary-based wrapper of :py:class:`LoadImage`.
    Thread-safe — stateless file reading only.
    Also handles Identity Tokenization for standard files.

    Args:
        keys: Keys whose values are file paths to load.
        config: Configuration dict (used for tokenization salt).
        allow_missing_keys: If True, skip missing keys instead of raising.
        fs: Optional :py:class:`AegisFileSystem` for cloud I/O.

    Example::

        transform = LoadImaged(keys=["image"], config=config)
        data = transform({"image": "/path/to/file.jpg"})
    """

    def __init__(
        self,
        keys: KeysCollection,
        config: Dict[str, Any],
        input_dir: str = "",
        allow_missing_keys: bool = False,
        fs: Optional['AegisFileSystem'] = None,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.transform = LoadImage()
        self.input_dir = input_dir
        self.fs = fs
        from monai_aegis.transforms.utility import AegisIdentityManager
        self.identity_manager = AegisIdentityManager.from_config(config)

    def __call__(self, data: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Load each keyed file path into a MetaTensor.

        Args:
            data: Input dictionary mapping keys to image file paths.

        Returns:
            Updated dictionary with loaded tensors and metadata.

        Raises:
            ImageLoadError: If any image file cannot be read.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            uri = str(d[key])
            try:
                from monai_aegis.transforms.utility import resolve_target_token
                target_token = resolve_target_token(
                    uri=uri,
                    identity_manager=self.identity_manager,
                    input_dir=self.input_dir,
                    fs=self.fs,
                )

                meta_tensor = self.transform(uri, fs=self.fs)
                d[key] = meta_tensor
                d[ck(key, ckeys.META_DICT)] = meta_tensor.meta
                d[ck(key, ckeys.TARGET_TOKEN)] = target_token
            except ImageLoadError:
                raise
            except Exception as e:
                raise ImageLoadError(
                    f"Unexpected error loading image: {e}",
                    uri=uri,
                    transform="LoadImaged",
                ) from e
        return d


class SaveImage(Transform):
    """Array transform: Save a redacted image (JPEG/PNG) to disk.

    Converts channel-first ``(C, H, W)`` MetaTensor back to HWC format
    and writes as PNG (lossless) or JPEG.

    Marked as ``ThreadUnsafe`` because it performs file I/O.

    Args:
        output_dir: Directory to write output images.
        output_ext: Extension for output files (default ``'.png'``).
        fs: Optional :py:class:`AegisFileSystem` for cloud I/O.
    """

    def __init__(
        self,
        output_dir: str,
        input_dir: str = "",
        output_ext: str = '.png',
        fs: Optional['AegisFileSystem'] = None,
    ) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.input_dir = input_dir
        self.output_ext = output_ext
        self.fs = fs

    def __call__(self, tensor: MetaTensor, uri: str, target_token: Optional[str] = None) -> str:
        """Save a redacted image.

        Args:
            tensor: Channel-first MetaTensor ``(C, H, W)`` to save.
            uri: Original uri (used to derive output filename).
            target_token: Optional identity token to replace the parent folder.

        Returns:
            Path to the saved file.
        """
        img_array = tensor.cpu().numpy() if hasattr(tensor, 'cpu') else np.array(tensor)

        # Channel-first → HWC for PIL
        if img_array.ndim == 3:
            if img_array.shape[0] == 1:
                img_array = img_array.squeeze(0)
            elif img_array.shape[0] == 3:
                img_array = np.moveaxis(img_array, 0, -1)

        # Normalize to uint8
        if img_array.dtype != np.uint8:
            if img_array.max() <= 1.1:
                img_array = (img_array * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)

        # Build output path (use target_token if passed, replacing top-level directory)
        from monai_aegis.transforms.utility import build_output_path
        out_path = build_output_path(
            uri=uri,
            output_dir=self.output_dir,
            input_dir=self.input_dir,
            target_token=target_token,
            is_cloud=self.fs is not None and self.fs.protocol != 'file',
            output_ext=self.output_ext
        )

        if self.fs is not None:
            self.fs.makedirs(self.fs.dirname(out_path))
            pil_img = Image.fromarray(img_array)
            with self.fs.open_write(out_path) as f:
                pil_img.save(f, format=self.output_ext.lstrip('.').upper())
        else:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            Image.fromarray(img_array).save(out_path)

        logger.info("Saved redacted image to %s", out_path)
        return out_path


class SaveImaged(MapTransform, ThreadUnsafe):
    """Dictionary transform: Save redacted images (JPEG/PNG) to disk.

    Looks up the MetaTensor at each key, converts to HWC, and saves.

    Args:
        keys: Keys of the data dictionary to save.
        output_dir: Directory to write output images.
        output_ext: Extension for output files (default ``'.png'``).
        allow_missing_keys: If True, skip missing keys instead of raising.
        fs: Optional :py:class:`AegisFileSystem` for cloud I/O.

    Example::

        pipeline = Compose([
            LoadImaged(keys=["image"]),
            RedactPixelPHId(keys=["image"], config=config),
            SaveImaged(keys=["image"], output_dir="./output"),
        ])
    """

    def __init__(
        self,
        keys: KeysCollection,
        output_dir: str,
        input_dir: str = "",
        output_ext: str = '.png',
        allow_missing_keys: bool = False,
        fs: Optional['AegisFileSystem'] = None,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.saver = SaveImage(output_dir=output_dir, input_dir=input_dir, output_ext=output_ext, fs=fs)

    def __call__(self, data: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Save redacted images found in the data dict.

        Args:
            data: Pipeline data dictionary.

        Returns:
            The data dictionary with ``{key}_saved_path`` added.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            tensor = d[key]
            if not isinstance(tensor, (MetaTensor, torch.Tensor)):
                continue

            meta = d.get(ck(key, ckeys.META_DICT), {})
            fpath = meta.get('filename_or_obj', '')
            if isinstance(fpath, list):
                fpath = fpath[0]
            if not fpath:
                continue

            out_path = self.saver(tensor=tensor, uri=fpath, target_token=d.get(ck(key, ckeys.TARGET_TOKEN)))
            d[ck(key, ckeys.SAVED_PATH)] = out_path

        return d

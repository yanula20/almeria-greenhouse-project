"""
src/almeria/io.py
=================

I/O layer for the Almería cross-resolution multimodal greenhouse dataset.

Provides
--------
- :class:`PNOATile`            : reader for a single PNOA orthoimage COG (0.25 m aerial)
                                 plus its XML metadata sidecar.
- :class:`S2Mosaic`            : reader for a Sentinel-2 multi-band GeoTIFF (10 m).
- :func:`load_greenhouse_polygons` : loader for the Junta de Andalucía greenhouse
                                 cartography (GeoPackage or shapefile), with CRS checks.
- :func:`summarise_raster`     : JSON-able summary of any GeoTIFF.
- :func:`summarise_polygons`   : JSON-able summary of any vector file.
- CLI: ``uv run python -m almeria.io <path>`` prints a one-page summary for any of the above.

Assumes all three modalities live in EPSG:25830 (ETRS89 / UTM zone 30N).

Paths below use ``$ALMERIA_DATA_ROOT`` — the absolute dataset root set in
``.env`` (see ``.env.example``). The dataset lives outside the repo, so pass
absolute paths; relative paths like ``data/...`` will not resolve. Invoke
through ``uv run`` so the project environment (with ``almeria`` and its geo
dependencies) is active — a bare ``python`` raises ``ModuleNotFoundError``.

Examples
--------
>>> import os
>>> root = os.environ["ALMERIA_DATA_ROOT"]
>>> tile = PNOATile(f"{root}/raw/pnoa/PNOA_MA_OF_ETRS89_HU30_h25_1058_1.tif")
>>> tile.assert_crs()
>>> print(tile.summary)
>>> print(tile.metadata.acquisition_date)

>>> s2 = S2Mosaic(f"{root}/raw/sentinel2/S2_almeria_aug2022.tif")
>>> s2.assert_crs()

>>> gdf = load_greenhouse_polygons(f"{root}/raw/polygons/invernaderos.gpkg")
>>> len(gdf)

CLI
---
# --type is optional; it is auto-detected from the extension (and, for .tif,
# from whether a .xml sidecar is present). Pass it explicitly only to override.
$ uv run python -m almeria.io $ALMERIA_DATA_ROOT/raw/pnoa/PNOA_MA_OF_ETRS89_HU30_h25_1058_1.tif --type pnoa
$ uv run python -m almeria.io $ALMERIA_DATA_ROOT/raw/sentinel2/S2_almeria_aug2022.tif --type s2 --json
$ uv run python -m almeria.io $ALMERIA_DATA_ROOT/raw/polygons/invernaderos.gpkg
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from rasterio.windows import Window

try:  # geopandas is only required when working with the polygon layer
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None  # type: ignore[assignment]


# All three modalities are expected to share this CRS.
EXPECTED_CRS = "EPSG:25830"  # ETRS89 / UTM zone 30N


# ---------------------------------------------------------------------------
# PNOA XML sidecar parser
# ---------------------------------------------------------------------------

@dataclass
class PNOAMetadata:
    """Parsed contents of a PNOA XML sidecar (ISO 19139).

    Every field is optional — the parser extracts what it can and leaves the
    rest as ``None`` so callers can write ``meta.acquisition_date or '<unknown>'``
    without guards.
    """

    file_identifier: Optional[str] = None    # e.g. "230721_PNOA_MA_OF_ETRS89_HU30_h25_1058_1"
    metadata_date: Optional[str] = None      # gmd:dateStamp — when the metadata was written
    acquisition_date: Optional[str] = None   # CI_Date with role="creation" — actual flight date
    crs: Optional[str] = None                # gmd:referenceSystemInfo
    resolution_m: Optional[float] = None     # gmd:spatialResolution
    sheet: Optional[str] = None              # title or fileIdentifier
    organisation: Optional[str] = None       # gmd:contact organisationName
    source_xml: Optional[Path] = None


# ISO 19139 namespaces used by PNOA metadata
_PNOA_NS = {
    "gmd": "http://www.isotc211.org/2005/gmd",
    "gco": "http://www.isotc211.org/2005/gco",
    "gml": "http://www.opengis.net/gml",
}


def _find_text(root: ET.Element, path: str) -> Optional[str]:
    """Namespace-aware text extraction. Returns ``None`` if the path doesn't
    match or the matched element has no text.
    """
    elem = root.find(path, _PNOA_NS)
    if elem is None or elem.text is None:
        return None
    text = elem.text.strip()
    return text or None


def parse_pnoa_xml(xml_path: Path) -> PNOAMetadata:
    """Parse a PNOA ISO 19139 XML sidecar.

    Uses namespace-aware XPath against the standard ISO 19115:2003 / 19139
    schema. PNOA's fileIdentifier and dateStamp live near the root; the flight
    date, CRS and spatial resolution live inside ``gmd:identificationInfo`` and
    ``gmd:referenceSystemInfo`` respectively.
    """
    meta = PNOAMetadata(source_xml=xml_path)
    if not xml_path.exists():
        return meta
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        return meta

    # File identifier — e.g. "230721_PNOA_MA_OF_ETRS89_HU30_h25_1058_1"
    meta.file_identifier = _find_text(
        root, "gmd:fileIdentifier/gco:CharacterString"
    )

    # Metadata date stamp (when the record was authored, not the flight date)
    meta.metadata_date = (
        _find_text(root, "gmd:dateStamp/gco:Date")
        or _find_text(root, "gmd:dateStamp/gco:DateTime")
    )

    # Responsible organisation (e.g. "Instituto Geográfico Nacional (IGN)")
    meta.organisation = _find_text(
        root, ".//gmd:contact//gmd:organisationName/gco:CharacterString"
    )

    # CRS — RS_Identifier/code holds the EPSG string or URN
    meta.crs = _find_text(
        root,
        ".//gmd:referenceSystemInfo//gmd:RS_Identifier/gmd:code/gco:CharacterString",
    )

    # Product creation date — CI_Date with codeListValue="creation" inside the
    # dataset's own MD_DataIdentification/citation block.
    #
    # IMPORTANT: in PNOA's ISO 19139 this is the orthophoto *product* creation
    # date (when IGN produced the mosaic), NOT the literal flight date. The
    # flight date is encoded only by batch convention (the 2023-07 product
    # batch covers August 2022 flights) and does not appear as a tag.
    #
    # The XPath deliberately walks MD_DataIdentification → citation directly,
    # which excludes the unrelated thesaurus CI_Date entries deeper in
    # descriptiveKeywords (those carry keyword-vocabulary publication years
    # like 2005 / 2008, not anything about the imagery itself).
    #
    # Note: we use explicit ``is not None`` checks because an Element with
    # only text and no children evaluates as falsy under bool(), which would
    # silently drop a perfectly good date through the ``or`` chain.
    creation_date: Optional[str] = None
    publication_date: Optional[str] = None
    citation_xpath = (
        ".//gmd:MD_DataIdentification/gmd:citation/gmd:CI_Citation"
        "/gmd:date/gmd:CI_Date"
    )
    for cidate in root.findall(citation_xpath, _PNOA_NS):
        role_elem = cidate.find("gmd:dateType/gmd:CI_DateTypeCode", _PNOA_NS)
        date_elem = cidate.find("gmd:date/gco:Date", _PNOA_NS)
        if date_elem is None:
            date_elem = cidate.find("gmd:date/gco:DateTime", _PNOA_NS)
        if role_elem is None or date_elem is None or date_elem.text is None:
            continue
        role_val = (role_elem.get("codeListValue") or role_elem.text or "").lower()
        text = date_elem.text.strip()
        if role_val == "creation" and creation_date is None:
            creation_date = text
        elif role_val == "publication" and publication_date is None:
            publication_date = text
    meta.acquisition_date = creation_date or publication_date

    # Spatial resolution (metres per pixel)
    dist = _find_text(root, ".//gmd:spatialResolution//gmd:distance/gco:Distance")
    if dist:
        try:
            meta.resolution_m = float(dist)
        except ValueError:
            pass

    # Sheet identifier — prefer the dataset title; fall back to fileIdentifier
    meta.sheet = (
        _find_text(root, ".//gmd:citation//gmd:title/gco:CharacterString")
        or meta.file_identifier
    )

    return meta


# ---------------------------------------------------------------------------
# Raster summary dataclass
# ---------------------------------------------------------------------------

@dataclass
class RasterSummary:
    """JSON-able summary of a GeoTIFF's headers."""

    path: Path
    crs: str
    bounds: tuple
    width: int
    height: int
    count: int            # number of bands
    dtype: str
    resolution: tuple     # (xres, yres) in CRS units (metres for EPSG:25830)
    nodata: Optional[float]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        d["bounds"] = tuple(self.bounds)
        d["resolution"] = tuple(self.resolution)
        return d


# ---------------------------------------------------------------------------
# PNOA raster reader
# ---------------------------------------------------------------------------

class PNOATile:
    """Reader for a single PNOA orthoimage COG (Cloud-Optimised GeoTIFF).

    Parameters
    ----------
    path : str | Path
        Path to the COG (typically ``.tif``).
    xml_path : str | Path | None
        Optional explicit path to the XML metadata sidecar. If ``None``, the
        constructor looks for a sibling ``.xml`` whose stem matches.
    """

    def __init__(
        self,
        path: str | Path,
        xml_path: Optional[str | Path] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._summary: Optional[RasterSummary] = None
        if xml_path is None:
            xml_path = self._find_xml_sidecar()
        self.xml_path: Optional[Path] = Path(xml_path) if xml_path else None
        self.metadata: PNOAMetadata = (
            parse_pnoa_xml(self.xml_path) if self.xml_path else PNOAMetadata()
        )

    def _find_xml_sidecar(self) -> Optional[Path]:
        # The PNOA delivery convention is <stem>.xml alongside the .tif.
        # We deliberately do NOT accept <stem>.tif.aux.xml — that's a GDAL PAM
        # auxiliary file (band stats / histograms), not PNOA metadata.
        candidate = self.path.with_suffix(".xml")
        return candidate if candidate.exists() else None

    @property
    def summary(self) -> RasterSummary:
        if self._summary is None:
            with rasterio.open(self.path) as src:
                self._summary = RasterSummary(
                    path=self.path,
                    crs=str(src.crs),
                    bounds=tuple(src.bounds),
                    width=src.width,
                    height=src.height,
                    count=src.count,
                    dtype=str(src.dtypes[0]),
                    resolution=tuple(src.res),
                    nodata=src.nodata,
                )
        return self._summary

    def read(
        self,
        window: Optional[Window] = None,
        bands: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Read all or part of the COG.

        Parameters
        ----------
        window : rasterio.windows.Window, optional
            Window in pixel space. If ``None``, reads the whole tile (memory-heavy
            for full PNOA tiles — prefer windowed reads in production).
        bands : list[int], optional
            1-indexed list of bands to read. ``None`` reads all bands.

        Returns
        -------
        numpy.ndarray
            Shape ``(bands, rows, cols)``.
        """
        with rasterio.open(self.path) as src:
            return src.read(indexes=bands, window=window)

    def assert_crs(self, expected: str = EXPECTED_CRS) -> None:
        """Raise ``ValueError`` if the tile's CRS does not match ``expected``."""
        actual = self.summary.crs
        expected_code = expected.split(":")[-1]
        if actual != expected and not actual.endswith(expected_code):
            raise ValueError(
                f"PNOA tile {self.path.name}: CRS {actual!r} != expected {expected!r}"
            )

    def __repr__(self) -> str:
        s = self.summary
        return (
            f"PNOATile({self.path.name}, {s.width}x{s.height}, "
            f"{s.count}b, res={s.resolution}, crs={s.crs})"
        )


# ---------------------------------------------------------------------------
# Sentinel-2 raster reader
# ---------------------------------------------------------------------------

class S2Mosaic:
    """Reader for a Sentinel-2 multi-band GeoTIFF (10 m).

    Identical interface to :class:`PNOATile` minus the XML sidecar — S2 metadata
    lives in the GeoTIFF tags themselves.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._summary: Optional[RasterSummary] = None

    @property
    def summary(self) -> RasterSummary:
        if self._summary is None:
            with rasterio.open(self.path) as src:
                self._summary = RasterSummary(
                    path=self.path,
                    crs=str(src.crs),
                    bounds=tuple(src.bounds),
                    width=src.width,
                    height=src.height,
                    count=src.count,
                    dtype=str(src.dtypes[0]),
                    resolution=tuple(src.res),
                    nodata=src.nodata,
                )
        return self._summary

    def read(
        self,
        window: Optional[Window] = None,
        bands: Optional[list[int]] = None,
    ) -> np.ndarray:
        with rasterio.open(self.path) as src:
            return src.read(indexes=bands, window=window)

    def assert_crs(self, expected: str = EXPECTED_CRS) -> None:
        actual = self.summary.crs
        expected_code = expected.split(":")[-1]
        if actual != expected and not actual.endswith(expected_code):
            raise ValueError(
                f"S2 mosaic {self.path.name}: CRS {actual!r} != expected {expected!r}"
            )

    def __repr__(self) -> str:
        s = self.summary
        return (
            f"S2Mosaic({self.path.name}, {s.width}x{s.height}, "
            f"{s.count}b, res={s.resolution}, crs={s.crs})"
        )


# ---------------------------------------------------------------------------
# Polygon loader (geopandas)
# ---------------------------------------------------------------------------

def load_greenhouse_polygons(
    path: str | Path,
    layer: Optional[str] = None,
    *,
    reproject: bool = True,
    verbose: bool = True,
):
    """Load the Junta de Andalucía greenhouse cartography.

    Parameters
    ----------
    path : str | Path
        Path to a ``.gpkg`` (preferred) or ``.shp`` file.
    layer : str, optional
        Layer name within a GeoPackage. If ``None``, geopandas picks the first
        (or only) layer.
    reproject : bool, default True
        If True and the file's CRS is not ``EXPECTED_CRS`` (EPSG:25830),
        the GeoDataFrame is reprojected. If False, a ``ValueError`` is raised
        on mismatch — useful for code paths that need to guarantee no
        coordinate transformation occurred.
    verbose : bool, default True
        Emit a notice on stderr when a reprojection is performed.

    Returns
    -------
    geopandas.GeoDataFrame
        Guaranteed in EPSG:25830 if ``reproject=True`` (default).

    Notes
    -----
    The Junta de Andalucía greenhouse cartography is delivered in EPSG:3042
    (ETRS89 / TM Zone 30 N-E), which uses the same projection parameters as
    EPSG:25830 but with a swapped axis order. The reprojection is therefore
    effectively an axis-order normalization rather than a true coordinate
    transformation, and is lossless at the polygon vertex level.
    """
    if gpd is None:
        raise ImportError(
            "geopandas is required to load polygon files "
            "(install with: uv add geopandas)"
        )
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    gdf = gpd.read_file(p, layer=layer) if layer else gpd.read_file(p)
    if gdf.crs is None:
        raise ValueError(f"Polygon file {p.name} has no CRS")

    src_epsg = gdf.crs.to_epsg()
    if src_epsg != 25830:
        if not reproject:
            raise ValueError(
                f"Polygon file {p.name}: CRS {gdf.crs} != expected {EXPECTED_CRS} "
                "(call with reproject=True to auto-transform)"
            )
        if verbose:
            print(
                f"[load_greenhouse_polygons] reprojecting {p.name}: "
                f"EPSG:{src_epsg} → {EXPECTED_CRS}",
                file=sys.stderr,
            )
        gdf = gdf.to_crs(25830)
    return gdf


# ---------------------------------------------------------------------------
# Standalone summarisers (used by the CLI)
# ---------------------------------------------------------------------------

def summarise_raster(path: Path) -> dict:
    """Open any GeoTIFF and return a JSON-able summary dict (no class wrapper)."""
    with rasterio.open(path) as src:
        return {
            "path": str(path),
            "crs": str(src.crs),
            "bounds": tuple(src.bounds),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": str(src.dtypes[0]),
            "resolution": tuple(src.res),
            "nodata": src.nodata,
        }


def summarise_polygons(path: Path) -> dict:
    """Open a vector file and return a JSON-able summary dict."""
    if gpd is None:
        raise ImportError("geopandas required (install with: uv add geopandas)")
    gdf = gpd.read_file(path)
    return {
        "path": str(path),
        "crs": gdf.crs.to_string() if gdf.crs else None,
        "feature_count": len(gdf),
        "geometry_types": sorted(set(gdf.geom_type.unique())),
        "fields": [c for c in gdf.columns if c != "geometry"],
        "total_bounds": tuple(gdf.total_bounds),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _classify(path: Path) -> str:
    """Best-effort guess at which kind of file we're looking at.

    PNOA tiles ship with a strict ``<stem>.xml`` sidecar (e.g.,
    ``PNOA_…_1058_1.tif`` → ``PNOA_…_1058_1.xml``). Sentinel-2 mosaics may have
    a ``<stem>.tif.aux.xml`` next to them — that's a GDAL PAM auxiliary file
    written by tools like QGIS or rasterio (band statistics, histograms) and
    is NOT PNOA metadata; we deliberately don't treat its presence as a PNOA
    signal.
    """
    ext = path.suffix.lower()
    if ext in {".tif", ".tiff"}:
        if path.with_suffix(".xml").exists():
            return "pnoa"
        return "s2"
    if ext in {".gpkg", ".shp"}:
        return "polygons"
    return "unknown"


def _main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m almeria.io",
        description=(
            "Print a one-page summary of a PNOA tile, Sentinel-2 mosaic, "
            "or greenhouse polygon file."
        ),
    )
    parser.add_argument("path", type=Path, help="Path to .tif, .gpkg, or .shp file.")
    parser.add_argument(
        "--type",
        choices=["pnoa", "s2", "polygons", "auto"],
        default="auto",
        help="Override auto-detection.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a JSON summary instead of human-readable text.",
    )
    args = parser.parse_args(argv)

    path: Path = args.path
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        return 1

    kind = args.type if args.type != "auto" else _classify(path)

    if kind == "pnoa":
        tile = PNOATile(path)
        summary = tile.summary.to_dict()
        summary["metadata"] = {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(tile.metadata).items()
        }
    elif kind == "s2":
        mosaic = S2Mosaic(path)
        summary = mosaic.summary.to_dict()
    elif kind == "polygons":
        summary = summarise_polygons(path)
    else:
        print(f"ERROR: cannot classify {path} (use --type to override)", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"=== {kind.upper()} :: {path.name} ===")
        for k, v in summary.items():
            print(f"  {k:20s} {v}")

    return 0


if __name__ == "__main__":
    sys.exit(_main())

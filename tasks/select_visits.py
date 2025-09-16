"""
select_visits.py

A Gen3 PipelineTask that, for each (tract, patch, band) quantum:
  1) draws one or more random sky positions inside the patch;
  2) finds all visit+detector ("calexp") exposures that image those positions;
  3) writes an afw BaseCatalog with one row per (point_id, visit, detector), including
     mjd, band, tract, patch, and the (ra, dec) of the random point.

Outputs a dataset called "timeseriesVisitTable" keyed by (skymap, tract, patch, band).

Why this shape?
- Downstream tasks (stamp generation + injection) often group by visit/detector.
- Carrying the "point_id" lets you keep multiple random lines-of-sight per patch.
- We keep the *position* (ra, dec) in every row, so later tasks don't need to re-load
  the random points.

Notes / assumptions:
- We query by a small sky region (a circle around each random point). This relies on
  the registry's spatial index for "calexp".
- If your Butler doesn't support spatial region queries for "calexp" in your collection,
  you can fall back to scanning candidates and doing a WCS footprint test — left here
  as a clearly marked extension point.

"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np

import lsst.pex.config as p
import lsst.skymap as skymap
import lsst.pipe.base.connectionTypes as c
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct

import lsst.afw.geom as afwGeom
import lsst.afw.table as afwTable
import lsst.afw.image as afwImage

# Sky geometry helpers
import lsst.geom as geom              # SpherePoint, Angle
import lsst.sphgeom as sphgeom        # Region/Circle for spatial registry queries


# ---------------------------
# Connections: I/O contracts
# ---------------------------

class SelectVisitsConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract", "patch", "band"),
):
    """
    - Takes the skyMap as a prerequisite input so we can get tract/patch WCS & bbox.
    - Writes a BaseCatalog (timeseriesVisitTable) per (tract, patch, band).
    """
    skyMap = c.PrerequisiteInput(
        name="skyMap",
        storageClass="SkyMap",
        dimensions=("skymap",),
        doc="SkyMap used to interpret tract/patch geometry.",
    )

    out = c.Output(
        name="timeseriesVisitTable",
        storageClass="BaseCatalog",
        dimensions=("skymap", "tract", "patch", "band"),
        doc="One row per (random point, visit, detector) that covers the point.",
    )


# ---------------------------
# Config: user-tunable knobs
# ---------------------------

class SelectVisitsConfig(PipelineTaskConfig, pipelineConnections=SelectVisitsConnections):
    """
    Pedagogical, minimal set of parameters.
    """
    n_random = p.IntField(
        default=1,
        doc="How many random points to draw inside each (tract,patch) quantum.",
        check=lambda x: x > 0,
    )
    seed = p.IntField(
        default=42,
        doc="RNG seed for reproducibility.",
    )
    radius_arcsec = p.FloatField(
        default=1.0,
        doc="Search radius around the random point for spatial query (arcsec). "
            "Keep small (~1–2 arcsec) to match ‘point at a position’ use case.",
        check=lambda x: x > 0.0,
    )
    # If your dataId already pins a single band, you can usually leave this empty.
    # If you want to override, list allowed bands here (e.g., ["g","r","i"]).
    bands = p.ListField(dtype=str, default=[], doc="Optional whitelist of bands to keep.")
    # Advanced: if your registry does not index calexp spatially, you can opt-in to
    # a safer-but-slower fallback that opens candidate calexps and checks WCS coverage.
    allow_wcs_fallback = p.Field(
        dtype=bool,
        default=True,
        doc="If no region-indexed hits are found, fall back to WCS footprint test.",
    )
    # Optional: limit number of calexp rows per point (useful for tests)
    max_rows_per_point = p.Field(
        dtype=int,
        default=0,
        doc="Maximum rows (visit/detector) to record per random point (0 = no limit).",
    )


# ---------------------------
# The Task
# ---------------------------

@dataclass
class _PointResult:
    """Container for rows produced for a single random sky position."""
    point_id: int
    ra: geom.Angle
    dec: geom.Angle
    rows: List[Tuple[int, int, str, float]]  # (visit, detector, band, mjd)


class SelectVisitsTask(PipelineTask):
    """
    Implementation notes
    --------------------
    • We implement `runQuantum` to access the quantum's dataId (tract, patch, band)
      and the registry/butler context.
    • We build a small afw BaseCatalog (Schema + rows) and PUT it to the designated
      output ref.

    Output schema fields (per row)
    ------------------------------
    - point_id    : int     (which random LoS this row belongs to)
    - visit       : int
    - detector    : int
    - band        : string  (short band, e.g., 'g','r','i')
    - mjd         : double  (TAI MJD from VisitInfo date)
    - ra          : double  (ICRS, degrees) – the random point
    - dec         : double  (ICRS, degrees)
    - tract       : int
    - patch       : string  (e.g., '3,5')
    """

    ConfigClass = SelectVisitsConfig
    _DefaultName = "selectVisits"

    # ---------------------------
    # Pipeline entry point
    # ---------------------------

    def runQuantum(self, butlerQC, inputRefs, outputRefs) -> None:
        """Gen3 runtime entry. Build the output catalog and persist it."""
        # Fetch the prerequisite skyMap object
        skyMap = butlerQC.get(inputRefs.skyMap)

        # The quantum's dataId gives us tract/patch/band for this "chunk"
        dataId = butlerQC.quantum.dataId
        tract_id = int(dataId["tract"])
        patch_id = dataId["patch"]          # often "x,y" string in DC2
        band_from_dataId = dataId.get("band", None)

        # Choose which band(s) to keep for selection.
        bands = self._resolve_bands(band_from_dataId)

        # Resolve tract/patch geometry and WCS
        tractInfo = skyMap[tract_id]
        patchInfo = self._get_patch_info(tractInfo, patch_id)
        wcs = tractInfo.getWcs()

        # Draw random points inside the *inner* bbox of the patch to avoid edges.
        rng = random.Random(self.config.seed + tract_id)  # change per tract
        random_points = [
            self._draw_random_point_in_patch(patchInfo, wcs, rng)
            for _ in range(self.config.n_random)
        ]

        # For each random point, query registry for calexps intersecting a small circle
        results: List[_PointResult] = []
        for pid, sp in enumerate(random_points):
            # Small circle region around the point (registry spatial query)
            region = self._make_circle_region(sp, self.config.radius_arcsec)

            rows = self._query_calexps_for_region(
                butler=butlerQC.butler,
                region=region,
                bands=bands,
                point=sp,
                allow_wcs_fallback=self.config.allow_wcs_fallback,
            )

            # Optional cap (useful in tests / demos)
            if self.config.max_rows_per_point > 0:
                rows = rows[: self.config.max_rows_per_point]

            results.append(_PointResult(point_id=pid, ra=sp.getRa(), dec=sp.getDec(), rows=rows))

        # Build and write the output BaseCatalog
        outCat = self._make_output_catalog(
            results=results,
            tract=tract_id,
            patch=str(patch_id),
        )
        butlerQC.put(outCat, outputRefs.out)

    # ---------------------------
    # Helpers
    # ---------------------------

    def _resolve_bands(self, band_from_dataId: str | None) -> List[str]:
        """Decide which bands to keep."""
        if self.config.bands:
            return list(self.config.bands)
        if band_from_dataId is not None:
            return [str(band_from_dataId)]
        # If neither is provided, do not filter by band.
        return []

    @staticmethod
    def _get_patch_info(tractInfo, patch) -> skymap.PatchInfo:
        """Return PatchInfo from a tract and a patch identifier."""
        # DC2 commonly uses "x,y" string in dataIds; support both.
        if isinstance(patch, str):
            x, y = [int(v) for v in patch.split(",")]
            return tractInfo.getPatchInfo(geom.Extent2I(x, y))
        # Some registries pass a pair/tuple
        if isinstance(patch, (tuple, list)):
            return tractInfo.getPatchInfo(geom.Extent2I(int(patch[0]), int(patch[1])))
        # Last resort (already a PatchInfo or numeric index)
        try:
            return tractInfo.getPatchInfo(patch)
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"Cannot resolve PatchInfo from patch={patch!r}") from e

    @staticmethod
    def _draw_random_point_in_patch(patchInfo, wcs: afwImage.Wcs, rng: random.Random) -> geom.SpherePoint:
        """Draw a random sky position inside the patch's inner bbox (safe region)."""
        bbox = patchInfo.getInnerBBox()
        x = rng.uniform(bbox.getMinX(), bbox.getMaxX())
        y = rng.uniform(bbox.getMinY(), bbox.getMaxY())
        p = geom.Point2D(x, y)
        return wcs.pixelToSky(p)  # -> SpherePoint (ICRS)

    @staticmethod
    def _make_circle_region(center: geom.SpherePoint, radius_arcsec: float) -> sphgeom.Region:
        """Build a small sphgeom Circle region for spatial registry queries."""
        vec = center.getVector()  # UnitVector3d
        radius_rad = (radius_arcsec / 3600.0) * math.pi / 180.0
        return sphgeom.Circle(sphgeom.UnitVector3d(vec.x, vec.y, vec.z), radius_rad)

    def _query_calexps_for_region(
        self,
        butler,
        region: sphgeom.Region,
        bands: List[str],
        point: geom.SpherePoint,
        allow_wcs_fallback: bool,
    ) -> List[Tuple[int, int, str, float]]:
        """
        Query registry for calexp dataset refs intersecting a region.
        Returns list of (visit, detector, band, mjd) for the *random point*.

        Implementation details:
        - We try a spatial query via the registry's region index.
        - We *optionally* filter by band either via WHERE (if available) or by
          opening the exposure and checking filter.
        - To get MJD robustly, we read VisitInfo date from the exposure header.
          (Alternative: join visit dimension records.)
        """
        rows: List[Tuple[int, int, str, float]] = []

        # ------ First, try a spatially indexed dataset query
        refs = list(
            butler.registry.queryDatasets(
                datasetType="calexp",
                region=region,           # spatial selection
                # leave "collections" unset here; runner provides search path
            )
        )

        # Optional: narrow by band at the registry level using WHERE, if your
        # registry exposes a 'band' or 'physical_filter' dimension for calexp.
        # This is commented by default because it varies by data release.
        # if bands:
        #     where = " OR ".join([f"band='{b}'" for b in bands])
        #     refs = list(butler.registry.queryDatasets("calexp", region=region, where=where))

        if not refs and allow_wcs_fallback:
            # ------ Fallback path (slower): scan candidate calexps nearby and test WCS coverage
            # You can implement a narrower candidate set using tract/patch heuristics if needed.
            # For compactness, we skip a full fallback implementation here.
            self.log.warning("No region-indexed calexp found; WCS fallback not implemented in this example.")

        # For each datasetRef, open a *lightweight* version of the exposure and extract metadata.
        # Note: getting MJD from VisitInfo needs the header. If this is too slow for you,
        # replace with a join on visit dimension records.
        for ref in refs:
            dataId = ref.dataId
            try:
                exp: afwImage.ExposureF = butler.getDirect(ref)  # direct read via ref; "F" = float
            except Exception:
                exp = butler.get("calexp", dataId)

            # Optional band filter (robust across registries)
            fil = exp.getFilter()  # FilterLabel
            band = getattr(fil, "bandLabel", None) or getattr(fil, "band", None) or str(fil)
            if bands and (band not in bands):
                continue

            # Time: use VisitInfo date (TAI). Convert to MJD.
            date = exp.getInfo().getVisitInfo().getDate()  # lsst.daf.base.DateTime
            mjd = date.toAstropy().mjd  # requires astropy in the env

            visit = int(dataId["visit"])
            detector = int(dataId["detector"])
            rows.append((visit, detector, str(band), float(mjd)))

        # Sort for stability (by visit, detector)
        rows.sort(key=lambda t: (t[0], t[1]))
        return rows

    @staticmethod
    def _make_output_catalog(
        results: Iterable[_PointResult],
        tract: int,
        patch: str,
    ) -> afwTable.BaseCatalog:
        """Create a BaseCatalog with the configured schema and fill rows."""
        schema = afwTable.Schema()
        k_point = schema.addField("point_id", type=int, doc="Index of the random LoS within this quantum.")
        k_visit = schema.addField("visit", type=int, doc="Visit ID")
        k_det = schema.addField("detector", type=int, doc="Detector ID")
        k_band = schema.addField("band", type=str, size=8, doc="Band label (e.g., 'g','r','i')")
        k_mjd = schema.addField("mjd", type=float, doc="TAI MJD from VisitInfo date")
        k_ra = schema.addField("ra", type=float, doc="Random point RA [deg]")
        k_dec = schema.addField("dec", type=float, doc="Random point Dec [deg]")
        k_tract = schema.addField("tract", type=int, doc="Tract ID")
        k_patch = schema.addField("patch", type=str, size=16, doc="Patch label, typically 'x,y'")

        cat = afwTable.BaseCatalog(schema)
        for pr in results:
            for (visit, det, band, mjd) in pr.rows:
                rec = cat.addNew()
                rec.set(k_point, pr.point_id)
                rec.set(k_visit, visit)
                rec.set(k_det, det)
                rec.set(k_band, band)
                rec.set(k_mjd, mjd)
                rec.set(k_ra, pr.ra.asDegrees())
                rec.set(k_dec, pr.dec.asDegrees())
                rec.set(k_tract, tract)
                rec.set(k_patch, patch)
        return cat

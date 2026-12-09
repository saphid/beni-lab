"""Request contract for `/v1/depth/traversability`, with rate-limited diagnostics for legacy requests.

Kept free of torch / cv2 so the app, the navigator and tests can import it anywhere.

Contract 1: the client sends `contract=1` and an explicit `cam_height_m` with every request. The server still
accepts legacy requests (no `contract`, possibly no `cam_height_m`), including the 0.24 m default height when
they name none, but counts them, logs them at most once per minute and reports the totals in `/health`.
A request naming any other contract, a contract-1 request without `cam_height_m`, or any request (legacy too)
whose supplied `cam_height_m` is not a finite number inside `CAM_HEIGHT_RANGE_M`, gets `ok: false` and never
reaches inference. A successful contract-1 reply carries `"contract": 1`.

A JSON body may repeat the contract, but may not override the query's: a body `contract` that is null, or that
differs from the query's, is refused before inference (`resolve_request_contract`).

Replies fail closed on the client (`check_depth_reply`). Server and client ship from the same commit, so a reply is
usable only if it is `ok: true`, says `"contract": 1`, carries every safety field as finite numbers of the right
shape inside the bounds the producer can emit, and carries the producer's coverage evidence: both valid fractions at
or above `DEPTH_MIN_VALID_COVERAGE`, and every sector it lists as unobserved reading blocked with no free ray. An
unversioned reply (an older server) is no scan.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEPTH_CONTRACT_VERSION = 1
# What the server has always assumed when a request carries no `cam_height_m`. Unchanged; only now visible.
LEGACY_DEFAULT_CAM_HEIGHT_M = 0.24
LOG_INTERVAL_S = 60.0
SUPPORTED_DEPTH_CONTRACTS = frozenset({DEPTH_CONTRACT_VERSION})
# Camera height a contract-1 request may name (the app clamps to the same range before it sends).
CAM_HEIGHT_RANGE_M = (0.16, 0.34)
NUM_SECTORS = 21  # == local_planner.NUM_DEPTH_SECTORS (kept here so this module stays import-light)
SECTOR_HALF_FOV_DEG = 45.0  # == local_planner.SECTOR_HALF_FOV_DEG
CENTER_SECTORS = slice(6, 15)  # the +-18 deg corridor `min_front_m` is the minimum of
# The bounds of everything `local_planner.compute_traversability_from_metric_depth` can emit (pinned against the
# producer in tests). Its distances never exceed SCAN_MAX_RANGE_M (nothing seen in a sector reads 3.5 m). 0 m is a
# sector it could not observe (blocked). A value outside these bounds is not a measurement, so the reply is invalid.
SCAN_MAX_RANGE_M = 3.5
DISTANCE_RANGE_M = (0.0, SCAN_MAX_RANGE_M)
CLIFF_RISK_RANGE = (0.0, 1.0)
GAP_DEG_RANGE = (-SECTOR_HALF_FOV_DEG, SECTOR_HALF_FOV_DEG)
# Safety fields every usable reply must carry: exactly NUM_SECTORS finite numbers each, and a finite min_front_m.
REQUIRED_SECTOR_FIELDS = ("sector_clearance_m", "sector_lip_m", "sector_cliff_risk")
SECTOR_FIELD_RANGES = {
    "sector_clearance_m": DISTANCE_RANGE_M,
    "sector_lip_m": DISTANCE_RANGE_M,
    "sector_cliff_risk": CLIFF_RISK_RANGE,
}
# Optional scalars: checked when present and not null (`from_api_dict` reads a null as blocked / narrow).
OPTIONAL_FIELD_RANGES = {
    "climbable_lip_dist_m": DISTANCE_RANGE_M,
    "climbable_landing_clear_m": DISTANCE_RANGE_M,
    "best_gap_clearance_m": DISTANCE_RANGE_M,
    "best_gap_deg": GAP_DEG_RANGE,
    "latency_ms": (0.0, math.inf),
}
# Rounding slack when comparing `min_front_m` with its own centre sectors (the producer rounds both to 1 mm).
MIN_FRONT_TOL_M = 1e-3
# Coverage thresholds, shared by the producer (`local_planner.compute_traversability_from_metric_depth`) and the
# client check. Less valid depth than this share of the forward field, or of its floor-facing part, and the scan is
# unusable. An unobserved sector reads blocked: clearance and lip 0 m, cliff risk 1, no obstacle point, no free ray.
DEPTH_MIN_VALID_COVERAGE = 0.5
COVERAGE_FIELDS = ("depth_valid_fraction", "depth_valid_floor_fraction")
UNOBSERVED_SECTOR_CLEARANCE_M = 0.0
UNOBSERVED_SECTOR_CLIFF_RISK = 1.0
SECTOR_STEP_DEG = 2.0 * SECTOR_HALF_FOV_DEG / (NUM_SECTORS - 1)


def parse_contract(value: Any) -> int | None:
    """`None` for an absent / blank contract (legacy); the version as an int; -1 if it is not an integer."""
    if value is None or isinstance(value, bool):
        return None if value is None else -1
    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return -1


def check_depth_request(contract: Any, cam_height_m: Any) -> tuple[float | None, str]:
    """Server side. Returns `(height to use, "")` or `(None, reason)` to refuse the request with `ok: false`.

    `cam_height_m=None` means the request named no height: legacy (no contract) gets `LEGACY_DEFAULT_CAM_HEIGHT_M`
    (old clients), contract 1 is refused. Any height a request does name, legacy or contract 1, must be a finite
    number inside `CAM_HEIGHT_RANGE_M`.
    """
    version = parse_contract(contract)
    if version is not None and version not in SUPPORTED_DEPTH_CONTRACTS:
        return None, f"unsupported_contract:{str(contract).strip()[:16]}"
    if cam_height_m is None:
        return (LEGACY_DEFAULT_CAM_HEIGHT_M, "") if version is None else (None, "contract_requires_cam_height_m")
    try:
        h = float(cam_height_m)
    except (TypeError, ValueError):
        return None, "invalid_cam_height_m"
    lo, hi = CAM_HEIGHT_RANGE_M
    if not math.isfinite(h) or not (lo <= h <= hi):
        return None, "cam_height_m_out_of_range"
    return h, ""


def resolve_request_contract(query_contract: Any, body: Any) -> tuple[Any, str]:
    """Server side, JSON requests: the one contract a request names across its query and its body.

    Returns `(contract, "")` or `(None, reason)` to refuse before inference. A body without a `contract` key leaves
    the query's (possibly absent) contract in force. A body that has the key must name a real contract: an explicit
    null or blank is refused, never read as "legacy". If the query names a contract too, the two must agree; any
    conflict, or an unparseable version on either side, is refused rather than letting one silently win.
    """
    if not isinstance(body, dict) or "contract" not in body:
        return query_contract, ""
    body_contract = body["contract"]
    body_v = parse_contract(body_contract)
    if body_v is None:
        return None, "invalid_contract:null"
    query_v = parse_contract(query_contract)
    if query_v is not None and (query_v != body_v or query_v == -1):
        return None, "conflicting_contract"
    return body_contract, ""


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _in(v: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= float(v) <= bounds[1]


def _check_pairs(data: dict[str, Any], key: str, first: tuple[float, float], second: tuple[float, float]) -> str:
    vals = data.get(key)
    if vals is None:
        return ""
    if not isinstance(vals, (list, tuple)):
        return f"bad_{key}"
    for pair in vals:
        if not (isinstance(pair, (list, tuple)) and len(pair) >= 2 and _finite(pair[0]) and _finite(pair[1])):
            return f"bad_{key}"
        if not (_in(pair[0], first) and _in(pair[1], second)):
            return f"out_of_range_{key}"
    return ""


def check_depth_reply(data: Any) -> str:
    """Client side. "" if `data` is a usable depth reply, else why it is not (fail closed).

    Contract 1 only: an unversioned reply (an older server) carries no coverage evidence, so it is no scan.
    Shape, finiteness and range: every number must lie inside what the producer can emit (`SECTOR_FIELD_RANGES`,
    `OPTIONAL_FIELD_RANGES`, points and rays within `SCAN_MAX_RANGE_M` and the sector fan), and `min_front_m` may not
    read clearer than its own centre sectors. Coverage: the producer's own thresholds (`COVERAGE_FIELDS` at or above
    `DEPTH_MIN_VALID_COVERAGE`), and every sector in `unobserved_sectors` reads blocked and has no free ray."""
    if not isinstance(data, dict):
        return "not_an_object"
    if data.get("ok") is not True:
        return "not_ok"
    if "contract" not in data:
        return "unversioned_reply"
    if parse_contract(data["contract"]) not in SUPPORTED_DEPTH_CONTRACTS:
        return f"unsupported_contract:{str(data['contract']).strip()[:16]}"
    for key in REQUIRED_SECTOR_FIELDS:
        vals = data.get(key)
        if not isinstance(vals, (list, tuple)) or len(vals) != NUM_SECTORS:
            return f"bad_{key}"
        if not all(_finite(v) for v in vals):
            return f"non_finite_{key}"
        if not all(_in(v, SECTOR_FIELD_RANGES[key]) for v in vals):
            return f"out_of_range_{key}"
    min_front = data.get("min_front_m")
    if not _finite(min_front):
        return "bad_min_front_m"
    if not _in(min_front, DISTANCE_RANGE_M):
        return "out_of_range_min_front_m"
    if float(min_front) > min(float(v) for v in data["sector_clearance_m"][CENTER_SECTORS]) + MIN_FRONT_TOL_M:
        return "min_front_m_exceeds_centre_sectors"
    for key, bounds in OPTIONAL_FIELD_RANGES.items():
        v = data.get(key)
        if v is None:
            continue
        if not _finite(v):
            return f"bad_{key}"
        if not _in(v, bounds):
            return f"out_of_range_{key}"
    fan = (-SECTOR_HALF_FOV_DEG, SECTOR_HALF_FOV_DEG)
    side = (-SCAN_MAX_RANGE_M, SCAN_MAX_RANGE_M)
    why = _check_pairs(data, "obstacle_points_local", DISTANCE_RANGE_M, side) or _check_pairs(
        data, "free_rays_local", fan, DISTANCE_RANGE_M
    )
    return why or _check_coverage(data)


def _check_coverage(data: dict[str, Any]) -> str:
    """The producer's coverage evidence, held to its own thresholds (sector fields already checked)."""
    for key in COVERAGE_FIELDS:
        v = data.get(key)
        if not _finite(v) or not _in(v, (0.0, 1.0)):
            return f"bad_{key}"
        if float(v) < DEPTH_MIN_VALID_COVERAGE:
            return f"insufficient_{key}"
    blind = data.get("unobserved_sectors")
    if not isinstance(blind, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) and 0 <= i < NUM_SECTORS for i in blind
    ):
        return "bad_unobserved_sectors"
    for i in blind:
        if (
            data["sector_clearance_m"][i] > UNOBSERVED_SECTOR_CLEARANCE_M
            or data["sector_lip_m"][i] > UNOBSERVED_SECTOR_CLEARANCE_M
            or data["sector_cliff_risk"][i] < UNOBSERVED_SECTOR_CLIFF_RISK
        ):
            return "unobserved_sector_not_blocked"
    for ray in data.get("free_rays_local") or []:
        # A ray within half a sector of an unobserved sector's centre would clear memory nothing was seen to clear.
        if any(abs(float(ray[0]) - (-SECTOR_HALF_FOV_DEG + i * SECTOR_STEP_DEG)) <= SECTOR_STEP_DEG / 2.0 for i in blind):
            return "free_ray_in_unobserved_sector"
    return ""


class DepthContractMonitor:
    """Counts depth requests that lack `contract` or `cam_height_m`; logs at most once per `log_interval_s`."""

    def __init__(
        self,
        *,
        log_interval_s: float = LOG_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        log: logging.Logger | None = None,
    ) -> None:
        self.log_interval_s = float(log_interval_s)
        self._clock = clock
        self._log = log or logger
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_without_contract = 0
        self.requests_missing_height = 0
        self.last_contract: str | None = None
        self._window_without_contract = 0
        self._window_missing_height = 0
        self._last_log_ts: float | None = None

    def note(self, *, contract: Any, height_given: bool) -> None:
        has_contract = contract is not None and str(contract).strip() != ""
        with self._lock:
            self.requests_total += 1
            if has_contract:
                self.last_contract = str(contract).strip()
            else:
                self.requests_without_contract += 1
                self._window_without_contract += 1
            if not height_given:
                self.requests_missing_height += 1
                self._window_missing_height += 1
            if not (self._window_without_contract or self._window_missing_height):
                return
            now = float(self._clock())
            if self._last_log_ts is not None and (now - self._last_log_ts) < self.log_interval_s:
                return
            self._log.warning(
                "Depth requests without contract=%d: %d since last report (%d total); without cam_height_m "
                "(defaulted to %.2f m): %d since last report (%d total)",
                DEPTH_CONTRACT_VERSION,
                self._window_without_contract,
                self.requests_without_contract,
                LEGACY_DEFAULT_CAM_HEIGHT_M,
                self._window_missing_height,
                self.requests_missing_height,
            )
            self._window_without_contract = 0
            self._window_missing_height = 0
            self._last_log_ts = now

    def health_fields(self) -> dict[str, Any]:
        with self._lock:
            return {
                "depth_contract_version": DEPTH_CONTRACT_VERSION,
                "requests_without_contract": self.requests_without_contract,
                "requests_missing_height": self.requests_missing_height,
            }

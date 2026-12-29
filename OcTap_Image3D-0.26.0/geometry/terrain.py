"""Terrain sampling with a separate density and bounded topology-preserving retry.

SPDX-License-Identifier: GPL-3.0-or-later
"""
import math
import time

from .cutout import (MAX_TERRAIN_FRONT_VERTICES, VertexBudgetError, analyze_cutout,
                     area_downsample, rasterize_path)

DEFAULT_DENSITY = 1. / 128.


def analyze_terrain(alpha, path_uv, *, density=DEFAULT_DENSITY,
                    alpha_threshold=.1, fine_outline=True, refine_edges=False, edge_guidance=None):
    """Return cutout CDT input without changing alpha or filling invalid holes.

    Density is an interval relative to the crop's longest side. Only a typed
    vertex-budget failure retries with fewer samples; malformed or empty input
    remains an error. The ordinary cutout default budget is unchanged.
    """
    if isinstance(density, bool) or not isinstance(density, (int, float)):
        raise ValueError('地形密度必须为有限数值')
    if not math.isfinite(density) or not .0001 <= density <= 1.:
        raise ValueError('地形密度必须在 0.0001–1 范围内')
    started = time.perf_counter()
    # A depth-invalid sample is a hard exclusion, even when it occupies less
    # than one analysis pixel. Area-averaging alpha alone would turn a 2x2
    # invalid hole in a large source back into opaque terrain. Keep soft alpha
    # for contour interpolation, but conservatively exclude every target cell
    # whose footprint overlaps an excluded source pixel.
    reduced = area_downsample(alpha, 1024)
    if reduced.shape != getattr(alpha, 'shape', None):
        import numpy as np
        coverage = area_downsample(np.asarray(alpha) > alpha_threshold, 1024)
        reduced = np.where(coverage >= 1. - 1e-10, reduced, 0.)
    alpha = reduced
    requested = effective = float(density)
    attempts = 0
    while True:
        attempts += 1
        try:
            analysis = analyze_cutout(alpha, path_uv, edge_length=effective,
                alpha_threshold=alpha_threshold, fine_outline=fine_outline,
                max_vertices=MAX_TERRAIN_FRONT_VERTICES, preserve_holes=True,
                refine_edges=refine_edges,edge_guidance=edge_guidance)
            break
        except VertexBudgetError:
            if effective >= 1.:
                raise
            if attempts == 1:
                # Jump near a feasible grid instead of repeatedly allocating
                # hundreds of thousands of samples for an extreme request.
                reduced = area_downsample(alpha, 1024)
                h, w = reduced.shape
                occupied = rasterize_path(path_uv, w, h) & (reduced > alpha_threshold)
                area = int(occupied.sum()) / max(w, h) ** 2
                estimate = math.sqrt(area / (MAX_TERRAIN_FRONT_VERTICES * .85))
            else:
                estimate = effective
            effective = min(1., max(effective * 1.5, estimate))
    relaxed = effective > requested
    analysis['stats'].update(requested_density=requested, effective_density=effective,
        density_relaxed=relaxed, density_attempts=attempts,
        front_vertex_budget=MAX_TERRAIN_FRONT_VERTICES,
        seconds=time.perf_counter() - started)
    analysis['warnings'] = ['地形已降低密度以保持顶点预算'] if relaxed else []
    return analysis

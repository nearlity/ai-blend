"""Image silhouette and generated surface evidence for automatic regular forms."""
import numpy as np


def classify(vertices, rgba):
    """Use both sources: a circular silhouette alone could be a flat coin."""
    try:
        from .shape_refinement import _sections
    except ImportError:
        from shape_refinement import _sections
    points = np.asarray(vertices)[::max(1, len(vertices)//60000)]
    mask = np.asarray(rgba)[..., 3] > .5
    y, x = np.nonzero(mask)
    report = dict(kind='OFF', reason='insufficient regular surface evidence')
    if len(x) < 64:
        return report
    width, height = np.ptp(x)+1, np.ptp(y)+1
    cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
    rows = np.flatnonzero(mask.any(1))
    left = np.argmax(mask[rows], axis=1)
    right = mask.shape[1]-1-np.argmax(mask[rows, ::-1], axis=1)
    middle = slice(len(rows)//10, -max(1, len(rows)//10))
    symmetry = float(np.std((left+right)[middle]/2)/(width/2))
    lo, hi = np.quantile(points, (.005, .995), axis=0)
    half = (hi-lo)/2
    if min(half) <= 1e-8:
        return report
    q = (points-(lo+hi)/2)/half
    sections = _sections(points)
    if len(sections) < 24:
        return report
    local = np.hypot(
        (points[:, 0]-np.interp(points[:, 1], sections[:, 0], sections[:, 1])) /
        np.maximum(1e-8, np.interp(points[:, 1], sections[:, 0], sections[:, 3])),
        (points[:, 2]-np.interp(points[:, 1], sections[:, 0], sections[:, 2])) /
        np.maximum(1e-8, np.interp(points[:, 1], sections[:, 0], sections[:, 4])))
    error = float(np.median(abs(local[abs(q[:, 1]) < .8]-1)))
    drift = float(np.max(np.std(sections[4:-4, 1:3], axis=0))/np.median(sections[4:-4, 3]))
    report.update(silhouette_symmetry=symmetry, section_error=error, axis_drift=drift,
                  front_aspect=float(width/height), depth_ratio=float(half[2]/half[0]))
    # Fit the outer contour, not the alpha area: cutaways have a large empty centre.
    radius = (width+height)/4
    radial = np.r_[np.hypot(left-cx, rows-cy), np.hypot(right-cx, rows-cy)]/radius
    circle_error = float(np.quantile(abs(radial-1), .9))
    ellipsoid_error = float(np.median(abs(np.linalg.norm(q, axis=1)-1)))
    report.update(circle_error=circle_error, ellipsoid_error=ellipsoid_error)
    if (.92 < width/height < 1.08 and circle_error < .035 and
            .25 < half[2]/half[0] < 1.4 and ellipsoid_error < .17 and drift < .07):
        return dict(report, kind='SPHERE', reason='circular silhouette and curved volume')
    variation = float(np.std(sections[4:-4, 3])/np.mean(sections[4:-4, 3]))
    report['profile_variation'] = variation
    columns=np.arange(mask.shape[1])
    top=np.max(np.where(mask,np.arange(mask.shape[0])[:,None],-1),axis=0)
    centre=abs(columns-cx)<width*.12
    rim=(abs(columns-cx)>width*.22)&(abs(columns-cx)<width*.42)
    lip_drop=float((np.quantile(top[rim],.8)-np.median(top[centre]))/height)
    report['lip_drop']=lip_drop
    # A visible lowered opening between the lip/raised rim supports adding an
    # interior. A flat or convex closed cap is not evidence of an opening.
    report['mouth_supported']=bool(lip_drop>.015)
    if symmetry < .12 and drift < .12 and error < .11 and height/width > 2.5 and variation < .25:
        return dict(report, kind='CYLINDER', reason='stable elongated axis and round sections')
    if symmetry < .12 and drift < .09 and error < .07 and 1.05 < height/width < 4 and .06 < variation < .4:
        return dict(report, kind='ROUND', reason='rotational vessel profile')
    return report


def vessel_cavity(vertices):
    """Require a flared rim/neck and a stable round body; never open arbitrary tops."""
    try:
        from .shape_refinement import _sections, smooth
    except ImportError:
        from shape_refinement import _sections, smooth
    p = np.asarray(vertices)
    sections = _sections(p[::max(1, len(p)//80000)], count=64)
    if len(sections) < 48:
        return None
    t, x, z, rx, rz = sections.T
    radius = np.minimum(smooth(rx, 3), smooth(rz, 3))
    top, bottom = np.quantile(p[:, 1], (.997, .003))
    height = top-bottom
    # Rounded shoulders taper to a pole; a vessel's mouth retains a wide annulus.
    rim = float(np.median(radius[-8:-3]))
    if rim < radius.max()*.3 or radius[-1] < rim*.45 or height < radius.max()*1.5:
        return None
    center = np.median(sections[8:-8, 1:3], axis=0)
    return dict(center=center.tolist(), levels=t.tolist(), radii=radius.tolist(),
                bottom=float(bottom), top=float(top), rim_radius=rim,
                wall=float(max(radius.max()*.09, height*.025)))

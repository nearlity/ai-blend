"""Frame an image in its own upright axes without changing the scene asset."""
from mathutils import Matrix, Vector
from bpy_extras.view3d_utils import location_3d_to_region_2d


def frame(context, reference):
    from .shape_ops import reference_frame
    from .cutout_hud import _overlap
    width, height, matrix = reference_frame(reference)
    region = context.region
    view = context.space_data.region_3d
    # A matrix quaternion can lose which axis was mirrored when scale is
    # negative. The image's actual horizontal/vertical axes define its front.
    right = matrix.col[0].to_3d().normalized()
    up = matrix.col[1].to_3d().normalized()
    normal = right.cross(up).normalized()
    rotation = Matrix((right, up, normal)).transposed().to_quaternion()
    view.view_rotation = rotation
    view.view_location = matrix.translation
    view.view_distance = 1.5 * max(width * matrix.col[0].to_3d().length,
                                  height * matrix.col[1].to_3d().length)
    view.view_perspective = 'ORTHO'
    view.update()
    corners = [matrix @ Vector((x*width, y*height, 0.))
               for x,y in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))]
    pixels = [location_3d_to_region_2d(region, view, p) for p in corners]
    if any(p is None for p in pixels):
        raise ValueError('无法确定图片在当前视图中的范围')
    left, right_overlap, bottom = _overlap(context)
    margin = 48.
    available_width = max(32., region.width-left-right_overlap-2*margin)
    available_height = max(32., region.height-bottom-2*margin)
    pixel_width = max(p.x for p in pixels)-min(p.x for p in pixels)
    pixel_height = max(p.y for p in pixels)-min(p.y for p in pixels)
    scale = max(pixel_width/available_width, pixel_height/available_height, 1e-6)
    view.view_distance *= scale
    units_per_pixel = width * matrix.col[0].to_3d().length / max(pixel_width, 1e-6) * scale
    center_x = (left+region.width-right_overlap)*.5
    center_y = (bottom+region.height)*.5
    view.view_location += right * ((region.width*.5-center_x)*units_per_pixel)
    view.view_location += up * ((region.height*.5-center_y)*units_per_pixel)
    view.update()

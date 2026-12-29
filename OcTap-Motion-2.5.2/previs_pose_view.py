"""Temporarily frame the selected performer to the right of the pose palette."""
from mathutils import Matrix, Vector
from bpy_extras.view3d_utils import location_3d_to_region_2d


def remember(area):
    space=area.spaces.active
    view=space.region_3d
    return (view.view_location.copy(),view.view_rotation.copy(),view.view_distance,view.view_perspective,
            space.show_region_ui,space.overlay.show_overlays)


def restore(area,state):
    space=area.spaces.active;view=space.region_3d
    view.view_location,view.view_rotation,view.view_distance,view.view_perspective=state[:4]
    space.show_region_ui,space.overlay.show_overlays=state[4:6]
    view.update()


def focus(board,context):
    space=board.area.spaces.active;view=space.region_3d;region=board.region;rig=board.rig
    scene=context.scene;graph=context.evaluated_depsgraph_get()
    objects=[o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig]
    if not objects:return
    space.show_region_ui=False
    space.overlay.show_overlays=False
    points=[v.matrix_world @ Vector(c) for o in objects for v in [o.evaluated_get(graph)] for c in v.bound_box]
    lower=Vector(tuple(min(p[i] for p in points) for i in range(3)))
    upper=Vector(tuple(max(p[i] for p in points) for i in range(3)))
    center=(lower+upper)*.5
    names=board.s.names
    if 'left_upper_arm' in names and 'right_upper_arm' in names:
        shoulders=rig.pose.bones[names['left_upper_arm']].head-rig.pose.bones[names['right_upper_arm']].head
        x=rig.matrix_world.to_3x3()@shoulders;x.z=0
    else:x=rig.matrix_world.to_3x3()@Vector((1,0,0));x.z=0
    if x.length<.001:x=Vector((1,0,0))
    x.normalize();up=Vector((0,0,1));back=x.cross(up)
    view.view_perspective='ORTHO'
    view.view_rotation=Matrix([x,up,back]).transposed().to_quaternion()
    view.view_location=center
    view.view_distance=max(.5,(upper-lower).length*2)
    view.update()
    def project(p):return location_3d_to_region_2d(region,view,p)
    mapped=[project(p) for p in points]
    if any(p is None for p in mapped):return
    room=region.width-board.x-board.width
    desired_height=board.grid.actor_height*board.scale*.86 if board.grid.stacked else region.height*.78
    if board.grid.stacked:room=region.width
    width=max(p.x for p in mapped)-min(p.x for p in mapped)
    height=max(p.y for p in mapped)-min(p.y for p in mapped)
    view.view_distance*=max(height/max(desired_height,20),width/max(room*.81,95),.04)
    view.update()
    midpoint=project(center);east=project(center+x)
    if midpoint is None or east is None or abs(east.x-midpoint.x)<.1:return
    target=region.width*.50 if board.grid.stacked else board.x+board.width+max(room,0)*.49
    view.view_location-=x*((target-midpoint.x)/(east.x-midpoint.x))
    if board.grid.stacked:
        target_y=(region.height+board.y+board.height)*.5
        view.view_location-=up*((target_y-midpoint.y)/(east.x-midpoint.x))
    view.update()

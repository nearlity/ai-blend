"""Explicit work-record ownership rules for the isolated delivery worker."""
from __future__ import annotations

import json
import re
from importlib import import_module

import bpy


# Only remove fields written by the add-on. In particular, no prefix rule,
# no rewriting arbitrary user paths/text, and no IK / rig contract fields.
GROUPS = {
    'octap_motion': ('properties', 'OM_Settings'),
    'octap_motion_shots': ('shot_timeline', 'OM_Shots'),
    'octap_motion_people': ('video_people', 'OM_People'),
    'octap_motion_blockout': ('blockout_scene', 'OM_Blockout'),
    'octap_motion_replacement': ('previs_replace', 'OM_Replacement'),
    'octap_motion_text': ('text_generation', 'OM_TextSettings'),
    'octap_motion_path': ('motion_path', 'OM_MotionPathSettings'),
}
RECORDS = frozenset('octap_' + key for key in """
previs_project previs_joint_review previs_result previs_generation_quality previs_acceptance
previs_prepared_job previs_initial_action previs_owner previs_identity previs_actor previs_actor_segment
previs_actor_segments previs_shot_id previs_motion_profile previs_schematic previs_character_family
previs_character_model previs_actor_sight previs_camera_finish previs_cast_height previs_cast_scale
previs_cast_sole_offset_max previs_cropped_arms previs_deck_contact previs_detail_anchor
previs_detail_role previs_detail detail_grip previs_door_entry previs_door_hand previs_edge_hold previs_edit_views
previs_fixed_partition previs_framing_near_side previs_framing_side previs_hand_side_source
previs_head_center previs_head_width previs_height_scale previs_insert_dolly previs_insert_lens_factor
previs_insert_lens_source previs_light_receivers previs_merged_cast previs_near_side_source
previs_observed_side previs_partial previs_partition_side previs_reach_posture previs_reach_source
previs_recovery_notice previs_replacement previs_seat_actor previs_seat_evidence previs_seat_floor_z
previs_seat_id previs_seat_observation_index previs_seat_track previs_source_lens_mm
previs_source_views previs_stationary_seat previs_temporal_finish previs_torso_facing_source
previs_torso_facing previs_transaction previs_ui_restored
blockout_id blockout_kind blockout_owner blockout_shot blockout_spec blockout_transaction blockout_group
scene_place set_asset block_motion_report block_preset block_sole_offset_max ground_camera_review
ground_budget_max_px ground_budget_limited_frames ground_limb_frames ground_sole_budget_px
held_exposure_keys interaction_review keyframe_review motionbricks_review motion_events
sparse_action sparse_actor_count sparse_camera_delta sparse_camera_error sparse_camera_layers
sparse_feedback sparse_result sparse_scene sparse_signature sparse_slot sparse_spacing dense_action
curve_version curve_events curve_report solved_signature prepared_rig_name stable_shoulders
stage_role stage_support stage_review stage_color_reason travel_solve travel_floor planted_frames
racket_grip racket_return racket_installed stage_installed stage_pitch stage_part scene_part_kind string_instrument string_review
planted_gap_before_m planted_gap_after_m performance_guard sole_clearance_frames limb_filtered_samples
agent_cast_color_overrides agent_cast_color_history agent_actor_range_originals agent_source_action
agent_actor_range_preview agent_animation_preview agent_camera_owner agent_camera_preview agent_cast_color_preview
agent_correction agent_edited agent_library_preview agent_part_kind agent_prop_preview agent_recovered_person_preview
agent_scene_restore agent_screen_parts_preview agent_seat_backup_mesh agent_seat_edit_mesh agent_seat_preview
agent_seat_prior agent_seat_prior_mesh cast_color_object_id cast_color_original_material cast_color_original_slot
source_path source_sha256 source_action source_fps source_range source_framing_samples source_framing_offset_px
motion_reference_hash motion_json_sha256 motion_npz_sha256 motion_sha256 target_fingerprint
retake_origin retake_index retake_job_id retake_previous retake_source_applied retake_source_result
plate_original plate_video people_backup people_manifest people_owner person_id local_edits
original_action preview_backup preview_refs hand_preview_refs library_before_apply
text_motion_path text_test_motion_path text_origin edit_proof edit_prior imported_range
shoulder_previous_action shoulder_previous_controls shoulder_repaired_action
prop_source prop_digest prop_install prop_summary prop_generation prop_source_frames prop_visible_frames
prop_restore_action prop_prior_action grasp_source_frames grasp_track hand_detail_id contact_hand_tracks
object_track_id object_track_label object_track_space output_template reference_widget torso_skin
exposure_playback_note exposure_outline_frames exposure_edit_scene exposure_playback_scene
weight_report ik_reach_migration rigify_ik_error quality quality_note street_review court_review
source_torso_fit_frames source_clothing_fit source_material_frames source_palm_support_frames
""".split()) | {'_octap_preview_revision'}
REQUIRED = {'octap_previs_project', 'octap_previs_joint_review', 'octap_previs_result',
            'octap_previs_generation_quality', 'octap_previs_prepared_job', 'octap_source_path',
            'octap_previs_source_views', 'octap_source_sha256', 'octap_motion_reference_hash'}
BACKUP_KEYS = {'octap_dense_action', 'octap_sparse_action', 'octap_agent_source_action',
               'octap_original_action', 'octap_prop_restore_action', 'octap_shoulder_previous_action'}


def register_groups():
    # Register PropertyGroup definitions only. Normal register() also changes
    # scenes, starts timers and installs frame-change handlers.
    for key, (module, typename) in GROUPS.items():
        if hasattr(bpy.types.Scene, key):
            continue
        mod = import_module('.' + module, __package__)
        if key == 'octap_motion_shots':
            bpy.utils.register_class(mod.previs_cast.OM_CastSlot)
        elif key == 'octap_motion_people':
            bpy.utils.register_class(mod.OM_Person)
        elif key == 'octap_motion_text':
            for cls in mod.text_controls.CLASSES:
                if issubclass(cls, bpy.types.PropertyGroup):
                    bpy.utils.register_class(cls)
        group = getattr(mod, typename)
        bpy.utils.register_class(group)
        setattr(bpy.types.Scene, key, bpy.props.PointerProperty(type=group))


def ids():
    # BlendData.all_ids isn't available on 4.5. Include embedded trees and
    # scene master collections, neither of which is a top-level ID list.
    seen = set()
    for prop in bpy.data.bl_rna.properties:
        if prop.type != 'COLLECTION' or prop.identifier == 'all_ids':
            continue
        for block in getattr(bpy.data, prop.identifier):
            for child in (block, getattr(block, 'node_tree', None), getattr(block, 'collection', None)):
                if isinstance(child, bpy.types.ID) and child not in seen:
                    seen.add(child)
                    yield child


def children(block):
    yield block
    if isinstance(block, bpy.types.Object):
        yield from block.modifiers
        yield from block.constraints
        if block.pose:
            for bone in block.pose.bones:
                yield bone
                yield from bone.constraints
    elif isinstance(block, bpy.types.Armature):
        yield from block.bones
        yield from block.collections_all
    elif isinstance(block, bpy.types.NodeTree):
        yield from block.nodes
    elif isinstance(block, bpy.types.Scene):
        yield from block.timeline_markers
        if block.sequence_editor:
            yield from block.sequence_editor.strips_all
    elif isinstance(block, bpy.types.Key):
        yield from block.key_blocks


def references(blocks):
    # An Action custom property can be addressed indirectly through a rig's
    # active action. Protect every occurrence of such a key, including NLA.
    paths = set()
    for block in blocks:
        ad = getattr(block, 'animation_data', None)
        if ad:
            for fc in ad.drivers:
                paths.add(fc.data_path)
                paths.add(fc.driver.expression)
                for var in fc.driver.variables:
                    paths.update(t.data_path for t in var.targets if t.data_path)
        if isinstance(block, bpy.types.Action):
            if not block.layers:
                paths.update(fc.data_path for fc in getattr(block, 'fcurves', ()))
            for layer in block.layers:
                for strip in layer.strips:
                    for bag in getattr(strip, 'channelbags', ()):
                        paths.update(fc.data_path for fc in bag.fcurves)
    text = '\n'.join(paths)
    keys = set(re.findall(r'\b_?octap_[a-zA-Z0-9_]+', text))
    return keys, text


def _owned(name):
    return name in RECORDS or re.fullmatch(r'octap_agent_preview_refs_[0-9a-f]{32}', name)


def _clean_group(group, protected, report, label, verify=False):
    changed = False
    try:
        keys = list(group.keys())
    except (AttributeError, TypeError):
        return False
    for key in keys:
        value = group[key]
        if _owned(key):
            if key in protected:
                if key in REQUIRED:
                    raise ValueError(f'{label} 的驱动或动画依赖制作记录 {key}，请先改用独立属性')
                report['protected'].add(key)
                continue
            if verify:
                raise ValueError(f'{label} 仍含有制作记录 {key}')
            del group[key]
            report['removed'].add(key)
            changed = True
            continue
        if key.startswith(('octap_', '_octap_')):
            report['protected'].add(key)
        elif not isinstance(group, dict):
            report.setdefault('retained_properties', set()).add(key)
        # Never descend through an ID pointer. Its owner is visited separately.
        if isinstance(value, bpy.types.ID):
            continue
        if isinstance(value, str) and 'octap_' in value and value.lstrip().startswith(('{', '[')):
            try:
                data = json.loads(value)
            except (ValueError, RecursionError):
                continue
            if _nested(data, protected, report, label, verify):
                group[key] = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
                changed = True
        elif not isinstance(value, (bytes, str, int, float)):
            changed |= _nested(value, protected, report, label, verify)
    return changed


def _nested(obj, protected, report, label, verify):
    if hasattr(obj, 'keys'):
        return _clean_group(obj, protected, report, label, verify)
    if isinstance(obj, (list, tuple)):
        changed = False
        for entry in obj:
            changed |= _nested(entry, protected, report, label, verify)
        return changed
    return False


def clear_group_settings(scene, report):
    for key in GROUPS:
        if not scene.is_property_set(key):
            continue
        group = getattr(scene, key)
        # Clearing fields rather than assigning defaults avoids RNA callbacks.
        for prop in group.bl_rna.properties:
            field = prop.identifier
            if field != 'rna_type' and group.is_property_set(field):
                group.property_unset(field)
        scene.property_unset(key)
        report['removed'].add(key)


def neutral_names(blocks, paths, report):
    # Only exact factory names plus Blender's collision suffixes. User edits
    # and names that appear in drivers or user scripts are left untouched.
    references = paths + '\n' + '\n'.join(t.as_string() for t in bpy.data.texts)
    factory = {
        'OcTap · 镜头预演': '镜头预演', 'OcTap · 场景白模': '场景白模',
        'OcTap · FK 身体': '人物网格', 'OcTap · 预演 FK': '人物骨架',
        'OcTap · 人形预演 FK': '人物骨架', 'OcTap · 镜头动作': '人物动作',
        'OcTap · 预演 IK': '人物控制器', 'OcTap · 预演背景': '镜头背景',
    }
    owner = {}
    for obj in bpy.data.objects:
        if not obj.get('octap_previs_owner'):
            continue
        family = obj.parent if obj.parent and obj.parent.type == 'ARMATURE' else obj
        if re.fullmatch(r'镜头 \S+ · 人物 \S+', family.name):
            for item in (obj, obj.data, getattr(obj.animation_data, 'action', None)):
                if item:
                    owner.setdefault(item, family.name)
    for block in blocks:
        if block.library or not block.get('octap_previs_owner') or block.asset_data:
            continue
        old = block.name
        base = re.sub(r'\.\d{3,}$', '', old)
        target = factory.get(base)
        if isinstance(block, bpy.types.Action):
            if re.fullmatch(r'OcTap · FK 身体(?:\.\d+)?Action', old):
                target = '网格动画'
            elif re.fullmatch(r'(?:OcTap · 镜头动作|镜头 \d+ · 人物 \d+ · (?:遮挡关节跟随|原片关节修整))(?:\.\d+)? · 自动精简', old):
                target = '动作'
        if isinstance(block, (bpy.types.Mesh, bpy.types.Object)) and re.fullmatch(
                r'OcTap WGT (?:chest|foot_fk\.L|forearm_fk\.L|hand_fk\.L|head|hips|neck|root|shin_fk\.L|thigh_fk\.L|torso|upper_arm_fk\.L)', base):
            target = '控制形状 · ' + base[10:]
        if (not target or old in references or block.override_library):
            if 'OcTap' in old:
                report['retained_names'].add(old)
            continue
        if block in owner:
            target = owner[block] + ' · ' + target.removeprefix('人物')
        block.name = target
        report['renamed'].append((block.bl_rna.identifier, old, block.name))


def clean(report):
    blocks = list(ids())
    protected, paths = references(blocks)
    if protected.intersection(GROUPS):
        raise ValueError('场景驱动或关键帧依赖插件设置，请先将其改为原生属性')
    # Take the ownership snapshot before removing any pointer properties.
    # An edited, shared or asset-marked Action is never a disposable fallback.
    backups = set()
    for owner in blocks:
        token = owner.get('octap_previs_owner')
        if not token:
            continue
        for key in BACKUP_KEYS:
            act = owner.get(key)
            if not isinstance(act, bpy.types.Action) or act.get('octap_previs_owner') != token:
                continue
            if (act.users != 1 or act.asset_data or act.use_fake_user or act.get('octap_local_edits')
                    or len(act.slots) > 1 or any(k not in RECORDS for k in act.keys())):
                report['retained_actions'].add(act.name)
            elif re.fullmatch(r'(?:OcTap · 镜头动作|镜头 \d+ · 人物 \d+ · (?:遮挡关节跟随|原片关节修整))'
                              r'(?:\.\d+)?(?: · 自动精简)?', act.name):
                backups.add(act)
    neutral_names(blocks, paths, report)
    actions = set(bpy.data.actions)
    for block in blocks:
        if block.library:
            continue
        if isinstance(block, bpy.types.Scene):
            clear_group_settings(block, report)
        for child in children(block):
            _clean_group(child, protected, report, block.name)
    for action in actions:
        if action.library or action.users or action.asset_data or action.use_fake_user:
            continue
        # Never rely on a name to delete a backup. A saved, user-visible slot
        # or shared/NLA assignment is protected by the real Blender ID count.
        if action in backups:
            report['discarded_actions'].append(action.name)
            bpy.data.actions.remove(action, do_unlink=False)
        else:
            action.use_fake_user = True
            report['retained_actions'].add(action.name)
    for block in ids():
        if not block.library:
            for child in children(block):
                _clean_group(child, protected, report, block.name, verify=True)
    return protected


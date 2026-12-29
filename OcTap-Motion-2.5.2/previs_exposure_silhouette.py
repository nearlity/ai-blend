"""Continue a known cropped actor across an exposure drop while its outline is measurable."""

import json
from pathlib import Path

import numpy as np


def _outline(gray, hint, old_width):
    import cv2

    gray = cv2.medianBlur(gray, 3)
    h, w = gray.shape
    lo, hi = np.percentile(gray, [8, 92])
    if hi - lo < 1.8:
        return None
    best, best_score = None, 0
    for frac in (0.05, 0.12, 0.20, 0.30, 0.42):
        threshold = lo + frac * (hi - lo)
        edges = []
        for y in np.linspace(0.18, 0.81, 10):
            line = gray[round(y * (h - 1))]
            dark = line <= threshold
            delta = np.diff(np.r_[0, dark, 0].astype(int))
            choices = []
            for left, right in zip(
                np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)
            ):
                span, center = right - left, 0.5 * (left + right)
                if (
                    left < 3
                    or right > w - 3
                    or not 0.08 * w < span < 0.44 * w
                    or abs(center - hint) > 0.13 * w
                    or not 0.48 * old_width < span < 2.15 * old_width
                ):
                    continue
                if (
                    min(
                        np.mean(line[max(0, left - 7) : left]),
                        np.mean(line[right : right + 7]),
                    )
                    <= threshold
                ):
                    continue
                cost = abs(center - hint) + 0.28 * abs(span - old_width)
                choices.append((cost, left, right))
            if choices:
                _, left, right = min(choices)
                edges.append((left, right))
        if len(edges) < 6:
            continue
        pair = np.median(edges, axis=0)
        spread = np.median(np.abs(np.array(edges) - pair), axis=0).sum()
        score = (
            len(edges) - 0.07 * spread - 0.025 * abs((pair[1] - pair[0]) - old_width)
        )
        if score > best_score:
            best_score, best = (
                score,
                (float(pair.mean()), float(pair[1] - pair[0]), len(edges)),
            )
    return best


def _trace(path, cut, end, fps, anchor, size, cancel):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return []
        cap.set(cv2.CAP_PROP_POS_FRAMES, cut - 1)
        seq = []
        previous_layout = None
        x, width = anchor
        shift, velocity, wide_frames = 0.0, 0.0, 0
        for at in range(cut - 1, end):
            cancel()
            ok, frame = cap.read()
            if not ok:
                break
            shape = (320, max(32, round(size[1] * 320 / size[0])))
            gray = cv2.cvtColor(
                cv2.resize(frame, shape, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            level = float(np.percentile(gray, 92))
            if (
                at == cut - 1
                and level < 44
                or at == cut
                and (level > 20 or level > seq[0][3] * 0.36)
            ):
                return []
            if at >= cut and level > 24:
                break
            reduced = cv2.resize(
                gray,
                (64, max(10, round(64 * size[1] / size[0]))),
                interpolation=cv2.INTER_AREA,
            )
            layout = cv2.equalizeHist(reduced).astype(float).ravel()
            layout -= layout.mean()
            length = np.linalg.norm(layout)
            if length < 1:
                break
            layout /= length
            if previous_layout is not None and layout @ previous_layout < (
                0.80 if at == cut else 0.47
            ):
                break
            previous_layout = layout
            value = _outline(gray, x, width)
            if value is None:
                break
            nx, span, edges = value
            if abs(nx - x) > (0.058 if at == cut else 0.09) * 320:
                break
            if at == cut - 1:
                origin, base = nx, span
            elif at == cut and (
                abs(nx - origin) > 0.047 * 320 or not 0.68 * base < span < 1.50 * base
            ):
                return []
            sides = np.array([nx - 0.5 * span, nx + 0.5 * span])
            if seq:
                px, pw = seq[-1][:2]
                changes = sides - np.array([px - 0.5 * pw, px + 0.5 * pw])
                # A shoulder can join one side of the head at low exposure.
                # Keep following the other independently visible contour.
                chosen = (
                    float(changes.mean())
                    if np.ptp(changes) < 0.085 * base
                    else float(changes[np.argmin(abs(changes - velocity))])
                )
                if abs(chosen - velocity) > 0.055 * 320:
                    break
                wide_frames = (
                    wide_frames + 1 if not 0.65 * base < span < 1.61 * base else 0
                )
                if wide_frames > round(0.12 * fps):
                    break
                shift += chosen
                velocity = 0.5 * velocity + 0.5 * chosen
            seq.append((nx, span, edges, level, shift))
            x = nx
            # Broad compressed silhouettes can briefly include a shoulder. Carry
            # its robust scale as a search window, not as a camera zoom.
            width = 0.70 * width + 0.30 * span
        return seq if len(seq) >= max(4, round(0.16 * fps)) + 1 else []
    finally:
        cap.release()


def _anchor(shot, actor, fps, width, height):
    folder = Path(shot["camera"]).parent.parent
    try:
        people = json.loads((folder / "people-result.json").read_text("utf8"))
        tracks = json.loads((folder / "people.json").read_text("utf8"))
        ids = actor.get("source_person_ids", [])
        rows = [
            r
            for r in people.get("results", [])
            if r["person_id"] in ids and r.get("review_data_path")
        ]
        if len(rows) != 1:
            return None
        row = rows[0]
        i = round(
            (shot["end"] - shot["first"] - 1) * tracks["fps"] / fps - row["first"]
        )
        with np.load(
            Path(row["review_data_path"]) / "projection-data.npz", allow_pickle=False
        ) as p:
            k = p["keypoints"]
        if i < 2 or i >= len(k):
            return None
        points = k[i - 2 : i + 1]
        nose, eyes = points[:, 0], points[:, 1:3]
        ear = max(
            (points[:, 3], points[:, 4]),
            key=lambda a: np.median(a[:, 2] * np.abs(a[:, 0] - nose[:, 0])),
        )
        span = np.abs(nose[:, 0] - ear[:, 0])
        if (
            np.min(nose[:, 2]) < 0.48
            or np.min(ear[:, 2]) < 0.41
            or np.min(eyes[:, :, 2].max(1)) < 0.50
            or np.median(span) < 0.24 * height
            or np.any(
                np.sign(nose[:, 0] - ear[:, 0]) != np.sign(nose[-1, 0] - ear[-1, 0])
            )
        ):
            return None
        return float(np.median((ear[:, 0] + nose[:, 0]) * 0.5) * 320 / width), float(
            np.median(span) * 1.40 * 320 / width
        )
    except (OSError, ValueError, KeyError, IndexError):
        return None


def refine(data, output, cancel, context_shots=None):
    try:
        from . import previs_source_exposure
    except ImportError:
        import previs_source_exposure
    previs_source_exposure.attach_blackouts(data, cancel, context_shots)
    if (
        data.get("motion_profile") != "SIMPLIFIED"
        or data.get("block_model") not in ('REFERENCE','RIGIFY')
        or any(data.get("cast_signature", []))
        or data["width"] < 2.35 * data["height"]
    ):
        return
    fps = data["fps"]
    size = (data["width"], data["height"])
    shots = {s["end"]: s for s in (context_shots or [])}
    shots.update((s["end"], s) for s in data["shots"])
    for shot in data["shots"]:
        prev = shots.get(shot["first"])
        if (
            shot["actors"]
            or shot.get("limb_detail_pending")
            or not prev
            or len(prev["actors"]) != 1
            or shot["end"] - shot["first"] > 0.85 * fps
            or shot.get("partials")
            or shot.get("detail_proxy")
        ):
            continue
        old = prev["actors"][0]
        if old.get("support") or old.get("exposure_outline"):
            continue
        profile = old.get("exposure_profile")
        if old.get("schematic") and profile is None:
            if prev not in data["shots"]:
                continue
            try:
                from . import previs_silhouette_face
            except ImportError:
                import previs_silhouette_face
            profile = previs_silhouette_face.measure(
                prev, old, data["source"], fps, size, cancel
            )
            if profile is None:
                continue
        if (
            not profile
            and old.get("presence", {}).get(
                "visible_range", [0, prev["end"] - prev["first"]]
            )[1]
            < prev["end"] - prev["first"]
        ):
            continue
        anchor = (
            (np.asarray(profile["samples"][-1])[[0, 2]] * 320 / size[0])
            if profile
            else _anchor(prev, old, fps, *size)
        )
        if anchor is None:
            continue
        seq = _trace(
            data["source"], shot["first"], shot["end"], fps, anchor, size, cancel
        )
        if not seq:
            continue
        if profile and not old.get("exposure_profile"):
            prev_out = Path(output) / f"shot-{int(prev['id']):02d}" / "exposure-outline"
            previs_silhouette_face.extend(prev, old, prev_out, profile)
        last = prev["end"] - prev["first"] - 1
        with np.load(old["data"], allow_pickle=False) as a:
            ix = a["indices"]
            if ix[-1] != last:
                continue
            count = len(seq) - 1
            pose = {
                k: np.repeat(a[k][-1:], count, axis=0)
                for k in ("world_rotations", "root_positions")
            }
        pose["indices"] = np.arange(count, dtype=ix.dtype)
        path = (
            Path(output)
            / f"shot-{int(shot['id']):02d}"
            / "exposure-outline"
            / "actor.npz"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **pose)
        actor = {
            k: old[k]
            for k in (
                "id",
                "kind",
                "schematic",
                "source_person_ids",
                "color_id",
                "display_color_id",
                "raw",
                "raw_sha256",
            )
            if k in old
        }
        actor.update(
            data=str(path),
            quality={
                "median_error_px": None,
                "mode": "cropped silhouette; inherited pose",
            },
            presence={"visible_range": [0, count]},
            exposure_outline={
                "source_shot": prev["id"],
                "source_actor": old["id"],
                "anchor_frame": prev["end"],
                "outline": [list(r) for r in seq],
                "sample_width": 320,
            },
        )
        shot["actors"].append(actor)
        try:
            from . import previs_source_exposure
        except ImportError:
            import previs_source_exposure
        envelope = previs_source_exposure.measure(data["source"], shot["first"], shot["end"], cancel)
        if envelope:
            shot["source_exposure"] = envelope


def inherit(scene, rig, actor, cameras, intrinsics, size):
    """Use the evaluated previous shot, so user-adjusted framing is preserved on a retake."""
    from bpy_extras.object_utils import world_to_camera_view

    from . import base_bodies, previs_portrait_framing, previs_retake

    evidence = actor["exposure_outline"]
    old = next(
        (
            o
            for o in scene.objects
            if o.type == "ARMATURE"
            and o.get(previs_retake.SHOT) == evidence["source_shot"]
            and o.get("octap_previs_actor") == evidence["source_actor"]
        ),
        None,
    )
    if old is None:
        return None
    previous_frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(evidence["anchor_frame"])
        cam = scene.camera
        if old.hide_render or cam is None:
            return None
        basis = np.asarray(cam.matrix_world.to_quaternion().to_matrix())
        obj = np.asarray(old.matrix_world.to_3x3())
        local = np.stack(
            [
                basis.T
                @ obj
                @ np.asarray(old.pose.bones[n].matrix.to_3x3())
                @ np.linalg.inv(np.asarray(old.data.bones[n].matrix_local.to_3x3()))
                @ base_bodies.MODEL_TO_BODY
                for n in base_bodies.NAMES
            ]
        )
        mesh = next(
            (
                o
                for o in old.children
                if o.type == "MESH" and o.vertex_groups.get("head")
            ),
            None,
        )
        if mesh is None:
            return None
        import bpy

        ev = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        group = mesh.vertex_groups["head"].index
        xy = np.array(
            [
                world_to_camera_view(
                    scene, cam, ev.matrix_world @ ev.data.vertices[v.index].co
                )[:]
                for v in mesh.data.vertices
                if any(g.group == group and g.weight > 0.9 for g in v.groups)
            ]
        )
        if not len(xy) or xy[:, 2].min() <= 0.04:
            return None
        screen = (xy.min(0) + xy.max(0)) * 0.5
        cx, cy, w = (
            screen[0] * size[0],
            (1 - screen[1]) * size[1],
            np.ptp(xy[:, 0]) * size[0],
        )
    finally:
        scene.frame_set(previous_frame, subframe=subframe)
    rows = np.array(evidence["outline"])
    lateral = 0.70 * rows[:, 4] + 0.30 * (rows[:, 0] - rows[0, 0])
    lateral[1:-1] = 0.20 * lateral[:-2] + 0.60 * lateral[1:-1] + 0.20 * lateral[2:]
    lateral = lateral[1:] * size[0] / evidence["sample_width"]
    # Texture collapses to as few as two luminance codes in the silhouette.
    # Its two independent edges locate the head laterally. Keep the last
    # observed depth and articulation until depth or joints are measured again.
    measured = np.column_stack(
        (cx + lateral, np.full(len(lateral), cy), np.full(len(lateral), w))
    )
    posed = cameras[:, None, :3, :3] @ local[None]
    rest = (
        np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])
        @ base_bodies.MODEL_TO_BODY
    )
    center = np.asarray(rig["octap_previs_head_center"]) @ base_bodies.MODEL_TO_BODY
    roots = previs_portrait_framing.frame_roots(
        posed,
        rest,
        center,
        rig["octap_previs_head_width"],
        measured,
        cameras,
        intrinsics,
    )
    rig["octap_exposure_outline_frames"] = len(lateral)
    return posed, roots

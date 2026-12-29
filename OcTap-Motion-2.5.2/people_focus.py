"""Choose which detected people need body inference, retaining every raw track."""
import numpy as np


def _sample_frames(manifest, frame_count=None):
    # A few *observed* boxes per second suffice for shot composition. Missing
    # detections are not evidence of stillness, especially at an occlusion.
    stride = max(1, round(manifest["fps"] / 6))
    count = manifest["frames"] if frame_count is None else min(manifest["frames"], frame_count)
    if frame_count is not None and count < manifest["fps"]:
        stride = min(stride, max(1, count // 8))
    return np.arange(0, count, stride)


def _samples(manifest, frames):
    boxes = np.full((len(manifest["tracks"]), len(frames), 4), np.nan)
    units = np.tile([manifest["width"], manifest["height"]], 2)
    for index, track in enumerate(manifest["tracks"]):
        for run in track["runs"]:
            slots = np.flatnonzero((frames >= run["first"]) & (frames < run["end"]))
            offsets = frames[slots] - run["first"]
            observed = run.get("observed")
            if observed is not None:
                slots = slots[np.asarray(observed, bool)[offsets]]
                offsets = frames[slots] - run["first"]
            boxes[index, slots] = np.asarray(run["boxes"], float)[offsets, :4] / units
    return boxes


def _travel(boxes, visible, upper=False):
    # The two ends of a box can disagree when a person is partly uncovered.
    anchors = np.stack(((boxes[:, :, 0] + boxes[:, :, 2]) / 2, boxes[:, :, 1 if upper else 3]), axis=2)
    delta = np.diff(anchors, axis=1)
    both = visible[:, :-1] & visible[:, 1:]
    camera = np.zeros((delta.shape[1], 2))
    for i in np.flatnonzero(both.sum(axis=0) >= 3):
        camera[i] = np.median(delta[both[:, i], i], axis=0)
    corrected = anchors - np.vstack((np.zeros(2), np.cumsum(camera, axis=0)))
    travel = np.zeros(len(boxes))
    for i in range(len(boxes)):
        slots = np.flatnonzero(visible[i])
        # Do not turn a jump between disconnected detections into real travel.
        for run in np.split(slots, np.where(np.diff(slots) > 1)[0] + 1):
            if len(run) >= 3:
                points = corrected[i, run]
                # A distant box may hop between two nearby silhouettes every
                # other sample. Measure travel supported across adjacent pairs.
                if len(run) >= 4:
                    points = (points[1:] + points[:-1]) / 2
                span = np.diff(np.percentile(points, [10, 90], axis=0), axis=0)[0]
                travel[i] = max(travel[i], np.hypot(span[0], span[1] * .5))
    return travel


def _foreground_area(areas, sample_fps):
    """A brief miss between two large detections doesn't give a side extra the lead."""
    largest = areas.max(axis=0).copy()
    for series in areas:
        seen = np.flatnonzero(series > 0)
        for left, right in zip(seen, seen[1:]):
            floor = min(series[left], series[right])
            if (1 < right-left <= .45*sample_fps and floor >= .15 and
                    floor >= .5*max(series[left], series[right])):
                largest[left+1:right] = np.maximum(largest[left+1:right], floor)
    return largest


def _cropped_duplicate(index, boxes, visible, areas):
    # A sleeve can be detected as a second person at the upper edge of a
    # close-up. Require a long shared upper crop AND coincident side edges,
    # so a child in front of an adult or an ordinary overlap stays selectable.
    current = boxes[index]
    slots = visible[index]
    if slots.sum() < 6 or np.mean(current[slots, 1] < .025) < .80:
        return False
    for other in np.flatnonzero((visible & slots).sum(axis=1) >= .82 * slots.sum()):
        if other == index:
            continue
        common = slots & visible[other]
        p, q = current[common], boxes[other, common]
        extent = np.maximum(0, np.minimum(p[:, 2:], q[:, 2:]) - np.maximum(p[:, :2], q[:, :2]))
        inside = np.prod(extent, axis=1) / np.maximum(areas[index, common], 1e-8)
        side = np.minimum(abs(p[:, 0] - q[:, 0]), abs(p[:, 2] - q[:, 2]))
        duplicate = ((inside > .83) & (q[:, 1] < .035) & (side < .04)
                     & (areas[index, common] < .60 * areas[other, common])
                     & ((q[:, 3] - q[:, 1]) > .70))
        if duplicate.mean() >= .72:
            return True
    return False


def _weak_wide_subject(index, boxes, visible, heights, travel, sample_fps):
    """Find small supporting tracks in a group even without a dominant close-up."""
    seen = np.flatnonzero(visible[index])
    # Keep people moving through the composition, including a small entrant.
    if not len(seen) or travel >= .05:
        return None
    height = heights[index, seen]
    peers = heights[:, seen]
    # Require two larger subjects in the same frames. A single large box
    # can be an outlier and should not set the scale of the entire shot.
    closer = (peers >= np.maximum(.20, 1.65 * height)).sum(axis=0) >= 2
    if len(seen) >= 2 and np.percentile(height, 80) < .14 and closer.mean() >= .75:
        return "distant_background"

    # A short detection in open space can switch on a full character in the
    # middle of a group shot. An edge entry or emergence behind another actor
    # is positive evidence even if little of the person's motion is visible.
    first, last = seen[0], seen[-1]
    span = last - first + 1
    if (span > .85 * sample_fps or span > .36 * visible.shape[1]
            or first < 2 or last >= visible.shape[1] - 2
            or np.percentile(height, 80) > .25
            or np.mean(visible[:, seen].sum(axis=0) >= 4) < .75):
        return None
    entry = boxes[index, first]
    if np.min(np.r_[entry[:2], 1 - entry[2:]]) < .05:
        return None
    nearby = boxes[:, first - 1:first + 1]
    extent = np.maximum(0, np.minimum(nearby[:, :, 2:], entry[2:])
                        - np.maximum(nearby[:, :, :2], entry[:2]))
    overlap = extent.prod(axis=2)
    overlap[index] = 0
    if np.any(overlap > .15 * np.prod(entry[2:] - entry[:2])):
        return None
    return "brief_unconfirmed_background"


def _ahead_of_row(index, boxes, visible, areas):
    """A separate middle-distance subject can stand still in front of a spectator row."""
    votes = 0
    seen = np.flatnonzero(visible[index])
    if len(seen) < 3 or len(boxes) < 5:
        return False
    for f in seen:
        crowd = boxes[:, f]
        x, top, right, foot = crowd[index]
        h = foot-top
        if not (.22 <= h <= .65 and right-x >= .045 and foot < .94):
            continue
        # A much closer actor would otherwise become the sole selection.
        if areas[:, f].max() < 3.5*areas[index, f]:
            continue
        heights = crowd[:, 3]-crowd[:, 1]
        row = (visible[:, f] & (heights >= .60*h) & (heights <= .81*h)
               & (abs(crowd[:, 1]-top) <= .07)
               & (crowd[:, 3] <= foot-max(.05, .15*h)))
        if row.sum() < 3:
            continue
        centers = (crowd[row, 0]+crowd[row, 2])*.5
        if (centers.min() < (x+right)*.5 < centers.max() and np.ptp(centers) > .16
                and np.ptp(crowd[row, 3]) <= max(.045, .16*h)):
            votes += 1
    return votes >= max(3, .66*len(seen))


def _portrait_background(video, frames, fps, boxes, visible, keep):
    """Test depth of field only for a crowded close-up with a single sharp subject."""
    retained = np.flatnonzero(keep)
    if len(retained) < 3 or len(frames) < 6:
        return []
    large = []
    for i in retained:
        seen = boxes[i, visible[i]]
        if len(seen):
            width, height = np.median(seen[:, 2:]-seen[:, :2], axis=0)
            if width >= .36 and height >= .66 and len(seen) >= .60*len(frames):
                large.append(i)
    if len(large) != 1 or np.max(visible[retained].sum(axis=0)) < 3:
        return []
    import cv2
    owner = large[0]
    cap = cv2.VideoCapture(str(video))
    votes = {i: [] for i in retained if i != owner}
    changes = {i: [] for i in votes}
    previous = {}
    locked = []
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            return []
        for slot in np.unique(np.linspace(0,len(frames)-1,min(16,len(frames))).round().astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(frames[slot]*rate/fps))
            ok,image = cap.read()
            if not ok:
                return []
            height=max(32,round(640*image.shape[0]/image.shape[1]))
            gray=cv2.cvtColor(cv2.resize(image,(640,height),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype('f4')
            # Compare fine and broad contrast at the same picture scale.
            # Smooth dark fabric alone supplies no evidence of focused detail.
            detail=[]
            for sigma in (1.,3.):
                delta=np.abs(gray-cv2.GaussianBlur(gray,(0,0),sigma))
                detail.append(cv2.boxFilter(delta,-1,(13,13))[6::13,6::13])
            fine,coarse=detail
            sharp=(coarse>1.9)&(fine>.235*(coarse+.9))
            blurred=(coarse>.42)&(fine<.20*(coarse+.9))
            if sharp.sum()<16:
                continue
            y,x=np.ogrid[6:height:13,6:640:13]
            def mask(i):
                l,t,r,b=boxes[i,slot]
                return ((x/640>l+.035*(r-l)) & (x/640<r-.035*(r-l))
                        & (y/height>t+.02*(b-t)) & (y/height<b-.06*(b-t)))
            main=cv2.dilate(mask(owner).astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
            focused=np.count_nonzero(sharp&main)>=.84*sharp.sum()
            locked.append(focused)
            tone=cv2.GaussianBlur(gray,(0,0),3.)[6::13,6::13]
            for i in votes:
                if visible[i,slot]:
                    other=mask(i)&~main
                    if other.sum()>=18:
                        share=np.count_nonzero(sharp&other)/other.sum()
                        soft=np.count_nonzero(blurred&other)/other.sum()
                        votes[i].append((focused,share,soft))
                        if i in previous:
                            old_slot,old_tone,old_mask=previous[i]
                            shared=old_mask&other
                            if (frames[slot]-frames[old_slot])/fps<=.42 and shared.sum()>=15:
                                change=(tone-old_tone)[shared]
                                changes[i].append(np.mean(abs(change-np.median(change))>17))
                        previous[i]=slot,tone,other
    finally:
        cap.release()
    if len(locked)<4 or np.mean(locked)<.80:
        return []
    omitted=[]
    for i, samples in votes.items():
        if len(samples)<3 or len(changes[i])<2 or max(changes[i])>.12:
            continue
        observed=boxes[i,visible[i]]
        centers=(observed[:,0]+observed[:,2])*.5
        moving_vertically=min(np.ptp(np.percentile(observed[:,j],[10,90])) for j in (1,3))>.16
        if np.ptp(np.percentile(centers,[10,90]))>.12 or moving_vertically:
            continue
        focus,share,soft=np.array(samples).T
        # Keep brief sharp appearances and visible independent entrances.
        if np.mean(focus)>=.75 and share.max()<.035 and np.median(soft)>.10:
            omitted.append(i)
    return omitted


def _crowd_background(video, frames, fps, boxes, visible, keep, head_travel):
    """Distinguish softer spectators from sustained foreground subjects in a crowded shot."""
    if len(frames)<8 or np.mean(visible.sum(axis=0)>=6)<.60:
        return []
    size=boxes[:,:,2:]-boxes[:,:,:2]
    areas=np.nan_to_num(np.prod(size,axis=2))
    near=(size[:,:,1]>=.72)&(size[:,:,0]>=.18)&(areas>=.55*areas.max(axis=0))
    leads=np.flatnonzero(keep & (near.mean(axis=1)>=.45))
    if len(leads)<2 or not visible[leads].any(axis=0).all():
        return []
    centers=(boxes[:,:,0]+boxes[:,:,2])/2
    tops=boxes[:,:,1]
    foreground_top=np.nanmin(tops[leads],axis=0)
    candidates=[]
    for i in np.flatnonzero(keep):
        seen=visible[i]
        if i in leads or not seen.any():
            continue
        # A true entrance can be softer than the speakers. Protect a change
        # of foreground scale and travel of the head relative to the crowd.
        if near[i].any() or head_travel[i]>np.median(size[i,seen,0]):
            continue
        # Similar head heights and sizes across the row distinguish a seated
        # audience from a third, isolated subject sharing the composition.
        neighbors=(np.abs(tops-tops[i])<.10)&(np.abs(size[:,:,0]-size[i,:,0])<.10)&(np.abs(centers-centers[i])>.06)
        neighbors[leads]=False
        if np.mean(neighbors[:,seen].any(axis=0))<.5 or np.median(tops[i,seen]-foreground_top[seen])<.055:
            continue
        candidates.append(i)
    if not candidates:
        return []

    import cv2
    scores={i:[] for i in candidates}
    cap=cv2.VideoCapture(str(video))
    try:
        rate=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate<=0:return []
        for slot in np.unique(np.linspace(0,len(frames)-1,min(20,len(frames))).round().astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(frames[slot]*rate/fps))
            ok,image=cap.read()
            if not ok:return []
            width=min(960,image.shape[1]);height=max(1,round(width*image.shape[0]/image.shape[1]))
            gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(width,height),interpolation=cv2.INTER_AREA).astype('f4')
            fine=np.abs(gray-cv2.GaussianBlur(gray,(0,0),1.))
            coarse=np.abs(gray-cv2.GaussianBlur(gray,(0,0),3.))
            foreground=np.zeros((height,width),bool)
            reference=[]
            for i in [*leads,*candidates]:
                if not visible[i,slot]:continue
                l,t,r,b=boxes[i,slot];w,h=r-l,b-t
                left,top,right,bottom=np.round(np.clip([l+.15*w,t+.04*h,r-.15*w,t+.55*h],0,1)*[width,height,width,height]).astype(int)
                roi=np.s_[top:bottom,left:right]
                detail=fine[roi];contrast=coarse[roi];exposed=np.ones(detail.shape,bool) if i in leads else ~foreground[roi]
                if i in leads:
                    x0,y0,x1,y1=np.round(np.clip(boxes[i,slot],0,1)*[width,height,width,height]).astype(int)
                    foreground[y0:y1,x0:x1]=True
                edges=(contrast>2)&exposed
                if edges.sum()<40 or exposed.sum()<100:continue
                spectrum=detail[edges].sum()/contrast[edges].sum()
                strength=np.percentile(detail[exposed],90)
                if i in leads:
                    if strength>=1.5:reference.append((spectrum,strength))
                elif reference:
                    ref_spectrum,ref_strength=np.median(reference,axis=0)
                    scores[i].append((spectrum/ref_spectrum,strength/ref_strength))
    finally:
        cap.release()
    omitted=[]
    for i,votes in scores.items():
        if len(votes)<3:continue
        spectrum,strength=np.asarray(votes).T
        # Either little fine detail at the same scale or a clear loss of
        # local contrast. A brief in-focus appearance protects the candidate.
        softer=(spectrum<.96)|(strength<.72)
        distinct=(np.median(spectrum)<.90 or np.median(strength)<.75)
        if distinct and softer.mean()>=.8 and not np.any((spectrum>1.03)&(strength>1.05)):
            omitted.append(i)
    return omitted


def _pan_residual(before, after, people, leads, candidate):
    """Compare torso features with camera motion fitted outside the tracked actors."""
    import cv2
    h,w = before.shape
    scale = np.array([w,h,w,h])
    def region(box):
        x,y,r,b = np.clip(box,0,1)*scale
        return np.s_[int(y):int(b),int(x):int(r)]
    background = np.full((h,w),255,'uint8')
    for box in people[leads]:
        if np.isfinite(box).all():
            background[region(box)] = 0
    x,y,r,b = people[candidate]
    torso = np.zeros_like(background)
    roi = region([x+.18*(r-x),y+.05*(b-y),r-.18*(r-x),y+.72*(b-y)])
    torso[roi] = background[roi]
    background[region(people[candidate])] = 0
    scene = cv2.goodFeaturesToTrack(before,220,.012,6,mask=background)
    body = cv2.goodFeaturesToTrack(before,65,.015,3,mask=torso)
    if scene is None or len(scene)<16 or body is None or len(body)<8:
        return None
    start = np.concatenate([scene,body])
    end,ok,_ = cv2.calcOpticalFlowPyrLK(before,after,start,None)
    if end is None:
        return None
    back,st,_ = cv2.calcOpticalFlowPyrLK(after,before,end,None)
    if back is None:
        return None
    valid = ok.ravel().astype(bool) & st.ravel().astype(bool) & (np.linalg.norm(back-start,axis=2).ravel()<1.4)
    bg,subject = valid[:len(scene)],valid[len(scene):]
    if bg.sum()<15 or subject.sum()<6:
        return None
    affine,inliers = cv2.estimateAffinePartial2D(scene[bg],end[:len(scene)][bg],ransacReprojThreshold=1.7)
    if affine is None or inliers.mean()<.52:
        return None
    tracked = body[subject]
    expected = cv2.transform(tracked,affine)
    shift = np.median(np.linalg.norm(expected-tracked,axis=2))
    error = np.percentile(np.linalg.norm(expected-end[len(scene):][subject],axis=2),75)
    return float(shift),float(error)


def _panning_spectators(video,frames,fps,boxes,visible,areas,reasons):
    """Only demote a small row member when its apparent travel follows the background."""
    if 'independent_motion' not in reasons or len(boxes)<5:
        return []
    size = boxes[:,:,2:]-boxes[:,:,:2]
    leads = np.flatnonzero(((areas>.13)&(size[:,:,0]>.24)).mean(axis=1)>=.65)
    if len(leads)<2:
        return []
    candidates = {}
    for i in (i for i,reason in enumerate(reasons) if reason=='independent_motion'):
        seen = np.flatnonzero(visible[i])
        if (len(seen)<5 or i in leads or np.percentile(size[i,seen,0],90)>.16 or
                np.any(areas[i,seen]>.25*areas[:,seen].max(axis=0))):
            continue
        row = ((abs(boxes[:,:,1]-boxes[i,:,1])<.12) & (abs(size[:,:,0]-size[i,:,0])<.10)
               & (abs((boxes[:,:,0]+boxes[:,:,2])-(boxes[i,:,0]+boxes[i,:,2]))>.03))
        row[leads] = False
        if row[:,seen].any(axis=0).mean()>=.45:
            candidates[i] = seen[np.unique(np.linspace(0,len(seen)-1,min(14,len(seen))).round().astype(int))]
    if not candidates:
        return []
    import cv2
    cap = cv2.VideoCapture(str(video))
    omitted = []
    try:
        rate=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate<=0:
            return []
        def gray(image):
            return cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),
                              (640,max(1,round(640*image.shape[0]/image.shape[1]))),interpolation=cv2.INTER_AREA)
        for i,slots in candidates.items():
            votes=[]
            for slot in slots:
                cap.set(cv2.CAP_PROP_POS_FRAMES,round(frames[slot]*rate/fps))
                ok,a=cap.read()
                if not ok or not cap.grab():
                    continue
                ok,b=cap.read()
                if not ok:
                    continue
                motion=_pan_residual(gray(a),gray(b),boxes[:,slot],leads,i)
                if motion:
                    votes.append((frames[slot],*motion))
            if len(votes)<4:
                continue
            times,shift,residual=np.array(votes).T
            moving=shift>=3.
            if (moving.sum()>=4 and np.ptp(times[moving])>=.6*fps and
                    np.all(residual<=np.maximum(2.6,.20*shift))):
                omitted.append(i)
    finally:
        cap.release()
    return omitted


def select_tracks(manifest, policy="KEY", frame_count=None, video=None):
    """Return the proposed local IDs. ALL and ambiguous group shots fail open."""
    ids = [track["id"] for track in manifest.get("tracks", [])]
    if policy not in {"KEY", "ALL"}:
        raise ValueError("未知的人物筛选模式")
    reasons = ["all_requested" if policy == "ALL" else "small_cast"] * len(ids)
    keep = np.ones(len(ids), bool)
    if policy == "KEY" and len(ids) > 2:
        frames = _sample_frames(manifest, frame_count)
        boxes = _samples(manifest, frames)
        sizes = np.maximum(0, boxes[:, :, 2:] - boxes[:, :, :2])
        areas = np.nan_to_num(np.prod(sizes, axis=2))
        visible = areas > 0
        largest = areas.max(axis=0)
        travel = _travel(boxes, visible)
        head_travel = _travel(boxes, visible, upper=True)
        sample_fps = manifest["fps"] / (frames[1]-frames[0] if len(frames)>1 else 1)
        foreground = _foreground_area(areas, sample_fps)
        dominant = largest >= .065
        # Compare relative scale within shared frames, including group shots
        # where no single person occupies the foreground.
        for i in range(len(ids)):
            seen = visible[i]
            if not seen.any():
                reasons[i] = "insufficient_observations"
                continue
            if _cropped_duplicate(i, boxes, visible, areas):
                reasons[i], keep[i] = "nested_upper_crop", False
                continue
            weak = _weak_wide_subject(i, boxes, visible, sizes[:, :, 1], travel[i], sample_fps)
            if weak:
                reasons[i], keep[i] = weak, False
                continue
            rival = dominant & seen & (visible.sum(axis=0) >= 3)
            if dominant.any() and rival.any():
                # A foreground entrance can leave some tracks visible almost
                # exclusively in the earlier, wider composition.
                rival = seen & (visible.sum(axis=0) >= 3)
            if rival.sum() < 2 or rival.sum() < .32 * seen.sum():
                reasons[i] = "no_dominant_rival"
                continue
            relative = np.sqrt(areas[i, rival] / largest[rival])
            if (frame_count is not None and frame_count<=.32*manifest['fps'] and len(ids)<=4
                    and visible[i].mean()>=.75 and np.median(sizes[i,seen,1])>.33
                    and np.median(sizes[i,seen,0])>.095 and np.median(relative)>.45):
                reasons[i]="short_group_composition"
                continue
            if np.percentile(relative, 80) >= .71:
                reasons[i] = "comparable_subject"
                continue
            focused = seen & (areas[i] >= .63 * foreground)
            # A brief foreground entrance still matters even when it is less
            # than a quarter of the shot. Require consecutive real samples so
            # isolated detector size spikes cannot create a foreground actor.
            close = focused & (areas[i] >= .065)
            enters_close = np.any(close[:-2] & close[1:-1] & close[2:])
            if focused[seen].mean() >= .27 or enters_close:
                reasons[i] = "takes_focus"
                continue
            if _ahead_of_row(i, boxes, visible, areas):
                reasons[i] = "distinct_midground_subject"
                continue
            center_x = (boxes[i, seen, 0] + boxes[i, seen, 2]) / 2
            peripheral = (min(np.percentile(center_x, 90), 1 - np.percentile(center_x, 10)) < .16
                          and np.ptp(np.percentile(center_x, [10, 90])) < .09
                          and np.median(relative) < .34)
            if not peripheral and travel[i] >= max(.050, .33 * np.sqrt(np.median(areas[i, seen]))):
                # A foreground body can uncover a stationary spectator from
                # head to waist. A changing box bottom alone is not walking.
                height = sizes[i, seen, 1]
                if (np.mean(visible[:, seen].sum(axis=0) >= 5) >= .6
                        and np.median(sizes[i, seen, 0]) < .19
                        and head_travel[i] < min(.045, .46*travel[i])
                        and np.ptp(np.percentile(height, [10,90])) > max(.07, .20*np.median(height))):
                    reasons[i], keep[i] = "stationary_partial_spectator", False
                    continue
                reasons[i] = "independent_motion"
                continue
            reasons[i], keep[i] = "background_scale_and_motion", False
        # Preserve coverage when a larger actor enters late or leaves early.
        # Re-evaluate after every addition because fragments can overlap.
        while True:
            uncovered = visible.any(axis=0) & ~visible[keep].any(axis=0)
            if keep.any() and uncovered.any():
                held = _foreground_area(areas[keep], sample_fps)
                uncovered &= largest >= .25 * held
            candidates = [i for i in np.flatnonzero(~keep) if reasons[i] != "nested_upper_crop"
                          and (visible[i] & uncovered).sum() >= 2]
            if not candidates:
                break
            chosen = max(candidates, key=lambda i: np.sum(areas[i, uncovered]))
            reasons[chosen], keep[chosen] = "covers_unrepresented_interval", True
        if video is not None:
            undecided = [i for i, reason in enumerate(reasons) if reason == 'background_scale_and_motion'
                         and not keep[i]]
            if undecided:
                try:from . import people_focus_travel
                except ImportError:import people_focus_travel
                for i in people_focus_travel.confirm(video, manifest, undecided, frame_count):
                    reasons[i], keep[i] = 'source_confirmed_travel', True
            for i in _portrait_background(video, frames, manifest['fps'], boxes, visible, keep):
                reasons[i], keep[i] = 'defocused_portrait_background', False
            for i in _crowd_background(video, frames, manifest['fps'], boxes, visible, keep,head_travel):
                reasons[i], keep[i] = 'defocused_crowd_background', False
            for i in _panning_spectators(video,frames,manifest['fps'],boxes,visible,areas,reasons):
                reasons[i], keep[i] = 'spectator_follows_camera_pan', False
    return dict(policy=policy, selected_ids=[p for p, yes in zip(ids, keep) if yes],
                suppressed_ids=[p for p, yes in zip(ids, keep) if not yes],
                reasons=dict(zip(ids, reasons)))

"""Keep an inferred close-pass partner near observed arms without modifying their owner."""
import json
from pathlib import Path
import numpy as np


def _rot(vector):
    """Rodrigues rotation in world space for a series of small pose offsets."""
    x, y, z = vector.T
    zeros = np.zeros_like(x)
    skew = np.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), -1).reshape(-1, 3, 3)
    a = np.linalg.norm(vector, axis=1)[:, None, None] / np.pi
    return np.eye(3) + np.sinc(a) * skew + 0.5 * np.sinc(a * 0.5) ** 2 * (skew @ skew)


def _minimize(evaluate, start, low, high, steps):
    """Bounded limited-memory BFGS. Keep only accepted, decreasing iterates."""
    x = np.clip(start, low, high)
    value, grad = evaluate(x)
    history = []
    for _ in range(steps):
        active = (x <= low) & (grad > 0) | (x >= high) & (grad < 0)
        direction = np.where(active, 0.0, -grad)
        if np.max(abs(direction)) < 1e-6:
            break
        factors = []
        for s, y, sy in reversed(history):
            alpha = direction.dot(s) / sy
            factors.append(alpha)
            direction -= alpha * y
        if history:
            _, y, sy = history[-1]
            direction *= sy / y.dot(y)
        else:
            direction *= 0.08 / max(abs(direction).max(), 0.08)
        for (s, y, sy), alpha in zip(history, reversed(factors)):
            direction += s * (alpha - direction.dot(y) / sy)
        direction[active] = 0.0
        if grad.dot(direction) >= 0.:
            history.clear()
            continue
        rate = min(1.0, 0.35 / max(0.35, abs(direction).max()))
        for _ in range(11):
            trial = np.clip(x + rate * direction, low, high)
            delta = trial - x
            descent = grad.dot(delta)
            if descent < 0.:
                new_value, new_grad = evaluate(trial)
                if new_value <= value + 1.e-4 * descent:
                    break
            rate *= 0.5
        else:
            if not history:
                break
            history.clear()
            continue
        change = new_grad - grad
        sy = change.dot(delta)
        if sy > 1.e-10:
            history.append((delta, change, sy))
            history = history[-12:]
        x, value, grad = (trial, new_value, new_grad)
    return x


def _shared_ticks(count, repeat):
    ticks = np.arange(count)
    for t in range(1, count):
        if t in repeat:
            ticks[t] = ticks[t - 1]
    return np.unique(ticks, return_inverse=True)[1]


def _fit(d, rawtags, fps, half_width, evidence, repeat, *, damp_spikes=False):
    """Bound a correction to both the current camera and the held-out source evidence.
    The ten columns are XY translation, elbow folds, shoulder drops, root yaw,
    shoulder turns and a lateral spine tilt. Never rotate the observed partner.
    """
    A = d['v1']
    B = d['v2']
    T = len(A)
    mask_head = rawtags == 15
    tags = np.r_[rawtags[~mask_head], 15]

    # Components are recovered from the actual rig weights. The round head has a fixed support radius.
    names = [0, 1, 2, 4, 5, 16, 17, 18, 19, 15]
    parts = [np.flatnonzero(np.isin(tags, [0, 6, 9] if k == 0 else [k])) for k in names]
    def compress(x):
        return np.concatenate([x[:, ~mask_head], x[:, mask_head].mean(1, keepdims=True)], axis=1)
    a = compress(A)
    b = compress(B)
    radii = np.max(np.linalg.norm(A[:, mask_head] - a[:, None, -1], axis=2), axis=1)
    radii_b = np.max(np.linalg.norm(B[:, mask_head] - b[:, None, -1], axis=2), axis=1)
    x_axis = d['cam'][:, :3, 0]
    z_axis = -d['cam'][:, :3, 2]
    eye = d['cam'][:, :3, 3]
    focal = d['proj'][:, 0, 0] * half_width
    I = np.arange(T)
    arms = np.array([5, 6, 7, 8])
    # Truncate the expected horizontal spread using robust typical box separation from non-held detections.
    training = evidence[np.arange(len(evidence)) % 3 != 1]
    scale = np.median(abs(training[:, 1]))
    def horizontal(p):
        x = p - eye
        return focal * np.sum(x * x_axis, axis=1) / np.sum(x * z_axis, axis=1)
    arc = horizontal(d['2_hips']) - horizontal(d['1_hips'])
    target = np.clip(arc, -1.16 * scale, 1.16 * scale)
    # Use only consistent signed separations. Each observation has a short support.
    ticks = training[:, 0].astype(int)
    reliable = (arc[ticks] * training[:, 1] > 0) & (np.abs(training[:, 1]) < 1.8 * scale)
    weight = np.exp(-0.5 * ((I[:, None] - ticks[reliable]) / (0.12 * fps)) ** 2)
    target = (target + weight @ training[reliable, 1]) / (1.0 + weight.sum(axis=1))
    # Re-open smoothly at the observed entrance and exit.
    u = np.minimum(I, T - 1 - I) / fps
    ease = np.clip(u / 0.37, 0.0, 1.0)
    ease = ease * ease * (3.0 - 2 * ease)
    target = target * ease + arc * (1 - ease)
    def project(p):
        x = p - eye
        den = np.sum(x * z_axis, 1)
        ratio = np.sum(x * x_axis, 1) / den
        return (focal * ratio, (focal / den)[:, None] * (x_axis - ratio[:, None] * z_axis))
    bx = project(d['2_hips'])[0]
    def normalize(v):
        return v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-8)
    def angle(v,w):
        return np.arccos(np.clip(np.sum(normalize(v)*normalize(w),1),-1,1))
    def arm(side):
        s, e, w = [d['1_' + side + '_' + k] for k in ('upper_arm', 'forearm', 'hand')]
        u, v = (e - s, w - e)
        axis = normalize(np.cross(u, v))
        cur = angle(u, v)
        # Lowering the upper arm rotates about the horizontal elbow plane. It never straightens the elbow.
        down = normalize(np.cross(u, np.array([0.0, 0.0, -1.0])))
        return (s, e, w, axis, cur, down)
    data = [arm('left'), arm('right')]
    def pose(p):
        """Fold around each measured hinge, then apply shoulder, spine and pelvis rotations."""
        t = np.column_stack((p[:, :2], np.zeros(T)))
        va = a.copy()
        transforms = []
        for j,(s,e,w,axis,cur,down) in enumerate(data):
            arm_ix = np.r_[parts[5 + j], parts[7 + j]]
            fore = parts[7 + j]
            ma = _rot(down * p[:, j + 4, None])
            mf = _rot(axis * p[:, j + 2, None])
            va[:, fore] = (va[:, fore] - e[:, None]) @ mf.transpose(0, 2, 1) + e[:, None]
            va[:, arm_ix] = (va[:, arm_ix] - s[:, None]) @ ma.transpose(0, 2, 1) + s[:, None]
            pivot_inner = (ma @ (e - s)[:, :, None])[:, :, 0] + s
            axis_inner = (ma @ axis[:, :, None])[:, :, 0]
            transforms.extend([(fore, axis_inner, pivot_inner, 2 + j), (arm_ix, down, s, 4 + j)])

        for j,(s,e,w,axis,cur,down) in enumerate(data):
            middle = np.broadcast_to([0.0, 0.0, 1.0], s.shape)
            twist = _rot(middle * p[:, 7 + j, None])
            ixs = np.r_[parts[5 + j], parts[7 + j]]
            va[:, ixs] = (va[:, ixs] - s[:, None]) @ twist.transpose(0, 2, 1) + s[:, None]
            for k in (j*2,j*2+1):
                ix, axis, point, col = transforms[k]
                transforms[k] = (ix, (twist @ axis[:, :, None])[:, :, 0], s + (twist @ (point - s)[:, :, None])[:, :, 0], col)
            transforms.append((ixs, middle, s, 7 + j))
        upper = np.flatnonzero(np.isin(tags, [6, 9, 15, 16, 17, 18, 19]))
        s = d['1_spine']
        axis = normalize(np.cross([0, 0, 1], x_axis))
        tilt = _rot(axis * p[:, 9, None])
        va[:, upper] = (va[:, upper] - s[:, None]) @ tilt.transpose(0, 2, 1) + s[:, None]
        transforms=[(ix,(tilt@u[:,:,None])[:,:,0],s+(tilt@(point-s)[:,:,None])[:,:,0],col)for ix,u,point,col in transforms]
        transforms.append((upper, axis, s, 9))
        pivot = d['1_hips']
        turn = np.broadcast_to([0.0, 0.0, 1.0], pivot.shape)
        yaw = _rot(turn * p[:, 6, None])
        va = (va - pivot[:, None]) @ yaw.transpose(0, 2, 1) + pivot[:, None]
        transforms=[(ix,(yaw@axis[:,:,None])[:,:,0],pivot+(yaw@(point-pivot)[:,:,None])[:,:,0],col)for ix,axis,point,col in transforms]
        transforms.append((np.arange(va.shape[1]), turn, pivot, 6))
        return (va + t[:, None], transforms, t)
    # Signed separating axis lower bound between all pairs of convex surface parts
    def directions(num):
        i = np.arange(num)
        theta = i * 2.39996323
        z = i / num
        half = np.column_stack((np.cos(theta) * np.sqrt(1 - z * z), np.sin(theta) * np.sqrt(1 - z * z), z))
        half = np.concatenate((half, np.eye(3)))
        return np.vstack((half, -half))
    dirs = directions(26)
    K = len(dirs)
    flip = (np.arange(K) + K // 2) % K
    def supports(x,r):
        h = x @ dirs.T
        sup = []
        idx = []
        for indices in parts[:-1]:
            q = h[:, indices]
            ii = q.argmax(1)
            sup.append(q[I[:, None], ii, np.arange(K)])
            idx.append(indices[ii])
        sup.append(h[:, -1] + r[:, None])
        idx.append(np.full((T, K), len(tags) - 1))
        return (np.stack(sup, axis=1), np.stack(idx, axis=1))
    ub, _ = supports(b, radii_b)
    mask = np.zeros((10, 10), bool)
    mask[np.ix_(arms, [0, 9])] = True
    mask[np.ix_([0, 9], arms)] = True
    self_pair = [(5, 6), (5, 8), (7, 6), (7, 8)] + [(k, j) for k in (7, 8) for j in (0, 9, 1, 2)]
    si, sj = np.array(self_pair).T
    def separation(u,v,i,j):
        raw = -u[:, i, :] - v[:, j, :][:, :, flip]
        k = raw.argmax(2)
        gap = raw[I[:, None], np.arange(len(i)), k]
        return (gap, k)
    ia, ja = np.indices((10, 10)).reshape(2, -1)
    ua0, _ = supports(a, radii)
    self0, _ = separation(ua0, ua0, si, sj)
    pair0, _ = separation(ua0, ub, ia, ja)
    def softpen(x):
        return np.maximum(0, x)
    units = np.array([0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.52])
    envelope = {}
    def objective(flat,report=False):
        """Differentiate screen and shell errors at the currently active support vertices."""
        p = flat.reshape(T, -1) * units
        va, transforms, t = pose(p)
        ua, idx = supports(va, radii)
        g, k = separation(ua, ub, ia, ja)
        selfgap, sk = separation(ua, ua, si, sj)
        # Encourage proximity to the other torso or head while keeping all shells separate.
        dist = g[:, mask.ravel()].min(1)
        group = np.flatnonzero(mask.ravel())[g[:, mask.ravel()].argmin(1)]
        dx = project(d['1_hips'] + t)
        err = bx - dx[0] - target
        out = np.zeros_like(p)
        loss = np.sum((err / 17) ** 2)
        out[:, :2] -= 2 * err[:, None] / 17 ** 2 * dx[1][:, :2]
        # constrained 3-D torso range; keep the inferred orbit from reversing on either side
        delta = (d['1_hips'] + t - d['2_hips'])[:, :2]
        length = np.linalg.norm(delta, axis=1)
        radius_error = softpen(length - 0.45)
        loss += np.sum((radius_error / 0.073) ** 2)
        out[:, :2] += 2 * radius_error[:, None] / 0.073 ** 2 * normalize(delta)
        # terminal shell loss, conservative zero-penetration
        overlap = np.minimum(g - 0.005, 0.0)
        loss += np.sum((overlap / safety) ** 2)
        dg = 2 * overlap / safety ** 2
        selfoverlap = np.minimum(selfgap - np.minimum(0.008, self0), 0.0)
        loss += np.sum((selfoverlap / safety) ** 2)
        dsg = 2 * selfoverlap / safety ** 2
        contact = softpen(dist - 0.004)
        loss += np.sum((contact / 0.021) ** 2)
        dg[I, group] += 2 * contact / 0.021 ** 2
        near = np.r_[5:9, 50:90:10]
        gi = near[np.argmin(g[:, near], axis=1)]
        trunk = softpen(g[I, gi] - 0.005)
        loss += np.sum((trunk / 0.013) ** 2)
        dg[I, gi] += 2 * trunk / 0.013 ** 2
        # analytic vertex gradients on active support planes
        vgrad = np.zeros_like(va)
        def active(i,j,k,weight,own=False):
            fr, h = np.nonzero(weight)
            z = k[fr, h]
            v = weight[fr, h, None] * dirs[z]
            np.add.at(vgrad, (fr, idx[fr, i[h], z]), -v)
            if own:np.add.at(vgrad,(fr,idx[fr,j[h],flip[z]]),v)
        # Limit additional screen accelerations of the whole body, including hands and soles.
        for idx2,speed,accel in zip((parts[0],parts[5],parts[6],parts[7],parts[8],parts[3],parts[4],[-1]),[13,18,18,20,20,18,18,12],[7,11,11,12,12,10,10,7]):
            q = va[:, idx2].mean(1) - eye
            r0 = a[:, idx2].mean(1) - eye
            plane = d['cam'][:, :3, :2].transpose(0, 2, 1)
            z = (z_axis * q).sum(1)
            uv = (plane @ q[:, :, None])[:, :, 0] / z[:, None] * focal[:, None]
            uv0 = (plane @ r0[:, :, None])[:, :, 0] / np.sum(z_axis * r0, 1)[:, None] * focal[:, None]
            jac = (focal[:, None, None] * plane - uv[:, :, None] * z_axis[:, None]) / z[:, None, None]
            dq = np.zeros_like(uv)
            for k1,div in ((1,speed),(2,accel)):
                dv = np.diff(uv, n=k1, axis=0)
                dr = np.diff(uv0, n=k1, axis=0)
                diff = softpen(np.linalg.norm(dv, axis=1) - np.linalg.norm(dr, axis=1) * 0.94)
                coeff = 0.48 if k1 == 1 else 0.75
                loss += np.sum((diff / div) ** 2) + coeff * np.sum((dv / div) ** 2)
                g0 = 2 / div ** 2 * (normalize(dv) * diff[:, None] + coeff * dv)
                if damp_spikes and k1 == 2:
                    # Keep original sharp turns. Penalize only additional
                    # acceleration beyond this part's measured upper range.
                    key = int(idx2[0])
                    if key not in envelope:
                        prior = np.linalg.norm(dr, axis=1)
                        envelope[key] = np.maximum(prior, np.percentile(prior, 95))
                    excess = softpen(np.linalg.norm(dv, axis=1) - envelope[key])
                    sigma = .0025*half_width
                    loss += np.sum((excess / sigma)**2)
                    g0 += 2*normalize(dv)*excess[:, None]/sigma**2
                dq[k1:] += g0
                if k1==1:dq[:-1]-=g0
                else:dq[:-2]+=g0;dq[1:-1]-=2*g0
            vgrad[:, idx2] += dq[:, None, :] @ jac / len(idx2)
        # Preserve order, including near-coincident crossings.
        original = arc
        wrong = softpen(np.minimum(abs(original), 2.0) - (bx - dx[0]) * np.sign(original))
        loss += np.sum((wrong / 0.25) ** 2)
        out[:, :2] += 2 * (wrong * np.sign(original))[:, None] * dx[1][:, :2] / 0.25 ** 2
        for vec in (z_axis,):
            initial = np.sum((d['2_hips'] - d['1_hips']) * vec, axis=1)
            dz = np.sum(t * vec, axis=1)
            bad = softpen((dz - initial) * np.sign(initial) + np.minimum(0.004, np.abs(initial)))
            loss += np.sum((bad / 0.0012) ** 2)
            out[:, :2] += 2 * (bad * np.sign(initial))[:, None] * vec[:, :2] / 0.0012 ** 2
        headpx, grad_head = project(va[:, -1])
        head_err = project(b[:, -1])[0] - headpx - 0.98 * scale * np.tanh(target / (0.55 * scale))
        loss += np.sum((head_err / 22.0) ** 2)
        vgrad[:, -1] -= 2 * head_err[:, None] * grad_head / 22.0 ** 2
        active(ia, ja, k, dg)
        active(si, sj, sk, dsg, True)
        out[:, :2] += vgrad[:, :, :2].sum(1)
        for ix,axis,pivot,j in transforms:
            deriv = np.cross(axis[:, None], va[:, ix] - t[:, None] - pivot[:, None])
            out[:, j] += (vgrad[:, ix] * deriv).sum((1, 2))
        # avoid extended strikes on a completely unobserved arm; keep measured velocity if not touching
        pref = np.zeros_like(p)
        for s in (0,1):pref[:,s+2]=np.clip(2.14-data[s][4],0,.8)*ease
        for s0 in (0,1):pref[:,s0+4]=(.32+.37*np.clip((2.1-data[s0][4])/.72,0,1))*ease
        units2 = np.array([0.34, 0.34, 0.35, 0.44, 0.4, 0.56, 0.38, 0.44, 0.44, 0.18])
        penalty = (p - pref) / units2
        loss += np.sum(penalty ** 2)
        out += 2 * penalty / units2
        dp = np.diff(p, axis=0)
        speeds = np.array([0.036, 0.036, 0.105, 0.105, 0.105, 0.105, 0.078, 0.105, 0.105, 0.046])
        velocity = dp / speeds
        loss += np.sum(velocity ** 2)
        grad = 2 * velocity / speeds
        vlen = np.linalg.norm(dp[:, :2], axis=1)
        extra = softpen(vlen - 1.0 / fps)
        loss += np.sum((extra / 0.00088) ** 2)
        grad[:, :2] += 2 * extra[:, None] * normalize(dp[:, :2]) / 0.00088 ** 2
        if damp_spikes:
            # A smoother projection cannot come at the cost of a sudden arm turn.
            limit = 4.5 / fps
            burst = softpen(np.abs(dp[:, 2:]) - limit)
            loss += np.sum((burst / .004)**2)
            grad[:, 2:] += 2*burst*np.sign(dp[:, 2:])/.004**2
        out[1:] += grad
        out[:-1] -= grad
        ddp = np.diff(dp, axis=0)
        ascl = speeds * 0.37
        accel = ddp / ascl
        loss += np.sum(accel ** 2)
        grad = 2 * accel / ascl
        out[2:] += grad
        out[:-2] += grad
        out[1:-1] -= 2 * grad
        if report:
            return dict(pair=g.min(1),self_delta=np.minimum(selfgap-np.minimum(self0,0),0.).min(1),dist=dist,group=group,dx=bx-dx[0],p=p,loss=loss)
        return (loss, (out * units).ravel())
    x = np.zeros((T, 10))
    bounds = []
    for j in range(T):
        for k in range(10):
            cap = 0.61 / 0.2 if k < 2 else max(0, 2.45 - data[k - 2][4][j]) if k < 4 else 1.0
            if k==9:cap=.355/.52
            lo = -cap if k < 2 or k >= 6 else 0 if k < 4 else -0.15
            bounds.append((lo * ease[j] ** 0.5, cap * ease[j] ** 0.5))


    excess = bx - project(d['1_hips'])[0] - target
    x[:,:2]=.40*(x_axis[:,:2]*excess[:,None]/focal[:,None]*np.sum((d['1_hips']-eye)*z_axis,1)[:,None]) *ease[:,None]/.20
    x[:, 2:4] = np.stack([np.clip(2.13 - s[4], 0, 0.75) for s in data], axis=1) * ease[:, None]
    x[:, 4:6] = np.stack([0.32 + 0.3 * np.clip((2.1 - s[4]) / 0.72, 0, 1) for s in data], axis=1) * ease[:, None]

    mapping = _shared_ticks(T, repeat)
    lo, hi = np.array(bounds).T.reshape(2, T, 10)
    lows = np.full_like(x, -np.inf)
    highs = np.full_like(x, np.inf)
    np.maximum.at(lows, mapping, lo)
    np.minimum.at(highs, mapping, hi)
    keep = np.r_[True, np.diff(mapping) > 0]

    def same_exposure(value):
        score, full_grad = objective(value.reshape(-1, 10)[mapping])
        gradient = np.zeros_like(value).reshape(-1, 10)
        np.add.at(gradient, mapping, full_grad.reshape(T, 10))
        return (score, gradient.ravel())

    values = x[keep].ravel()
    low = lows[:keep.sum()].ravel()
    high = highs[:keep.sum()].ravel()
    for safety in (.012, .003, .0008, .00035):
        values = _minimize(same_exposure, values, low, high, 115)
    result = objective(values.reshape(-1, 10)[mapping], True)
    result['va'] = pose(result['p'])[0]
    result['original'] = arc
    result['original_gap'] = pair0[:, mask.ravel()].min(1)
    result['baseline'] = a
    result['tags'] = tags
    return result


def _request(data):
    """Only an explicitly inferred actor in one uncut, unprotected shot is eligible."""
    shots = data.get('shots', ())
    fps = float(data.get('fps', 0.0))
    if (data.get('block_model') != 'REFERENCE' or len(shots) != 1
            or not 12 <= fps <= 60 or data.get('cut_frames') or data.get('cutaways')):
        return
    shot = shots[0]
    source = shot.get('occlusion_relink') or {}
    event = source.get('inferred_partner') or {}
    if (source.get('policy') != 'paired_appearance_and_contact'
            or not event or not shot.get('camera') or any(shot.get(key) for key in
            ('contact_groups', 'held_props', 'cutaway_gaps', 'cut_frames', 'cutaways', 'insert', 'detail'))):
        return
    lo, hi = (event['first'], event['end'])
    a, b = (str(event['actor']), str(event['partner']))
    count = int(shot['end']) - int(shot['first'])
    if (type(lo) is not int or type(hi) is not int or a == b or lo < 3 or hi > count-3
            or not .55*fps <= hi-lo <= 3*fps or event.get('observations', 0) < 8):
        return
    scale = float(event['typical_separation_px'])
    if not (.035*data['width'] <= scale <= .28*data['width']
            and 0 <= event['held_out_px'] < .45*scale
            and 0 <= event['fit_error_px'] < .60*scale):
        return
    actors = shot['actors']
    marked = [row for row in actors if row.get('inferred_partner_range')]
    if len(marked) != 1:
        return
    actor = marked[0]
    if (actor['inferred_partner_range'] != [lo,hi] or str(actor['id']) != a
            or not set(range(lo,hi)).issubset(actor.get('continuity_inferred', ()))
            or not actor.get('source_person_ids') or actor.get('support')
            or actor.get('schematic') or actor.get('held_props') or actor.get('contact_group')):
        return
    # The source changes owner, and a different source must re-observe the actor.
    routes = source.get('routes', ())
    def assigned(row):
        return str(row['assigned'])
    entry = [r for r in routes if assigned(r) == a and r['end'] == lo]
    exit_rows = [r for r in routes if assigned(r) == a and r['first'] == hi]
    inner = [r for r in routes if max(r['first'], lo) < min(r['end'], hi)]
    if (len(entry) != 1 or len(exit_rows) != 1 or len(inner) != 1
            or assigned(inner[0]) != b or inner[0]['first'] != lo or inner[0]['end'] <= hi
            or entry[0]['source'] != inner[0]['source'] or exit_rows[0]['source'] == inner[0]['source']
            or not any(assigned(r) == b and r['end'] == lo for r in routes)):
        return
    return (shot, actor, a, b, lo, hi)


def _paired_boxes(rows, ids, event, repeat, width, height, fps):
    """Confirm recurring wide, overlapping torso boxes, with clean incoming and outgoing pairs."""
    lo, hi = (event['first'], event['end'])
    visible, evidence = ([], [])
    for tick in range(lo-3,hi+3):
        if tick in repeat:
            continue
        detections = [x for x in rows[tick] if float(x['confidence']) >= 0.35]
        if len(detections) > 2:
            return
        anchor = [x for x in detections if str(x['id']) in ids]
        if len(detections) != 2 or len(anchor) != 1:
            continue
        left, right = [np.asarray(x['box'], float) for x in sorted(detections, key=lambda v: v is not anchor[0])]
        if left.shape != (4,) or right.shape != (4,) or not np.isfinite([left,right]).all():
            return
        sizes = np.array([left[2:] - left[:2], right[2:] - right[:2]])
        if sizes[:,1].min() < .28*height or sizes[:,0].min() < .06*width:
            continue
        overlap = np.maximum(0.0, np.minimum(left[2:], right[2:]) - np.maximum(left[:2], right[:2]))
        share = np.prod(overlap) / np.prod(sizes, axis=1).min()
        if share >= .18:
            visible.append(tick)
        if (tick < lo or tick >= hi or min(left[0],right[0]) < .02*width
                or max(left[2],right[2]) > .98*width):
            continue
        dx = (left[0] + left[2] - right[0] - right[2]) * 0.5
        span = sizes[:, 0].max()
        if (.13*span <= abs(dx) <= span and abs(left[1]-right[1]) < .45*sizes[:,1].min()):
            evidence.append((tick - lo, dx))
    supported = [t for t in visible if lo <= t < hi]
    held = [row[0] + lo for row in evidence[1::3]]
    if (len(evidence) < 8 or len(evidence) != event['observations'] or held != event.get('held_out_indices')
            or len(supported) < max(6,.7*len(evidence)) or np.ptp(supported) < .3*(hi-lo)
            or np.diff(np.r_[lo,supported,hi]).max() > 1.1*fps
            or not any(t < lo for t in visible) or not any(t >= hi for t in visible)):
        return
    return np.array(evidence, float)


def _evidence(shot,actor,data):
    folder = Path(shot['camera']).parent.parent
    manifest = json.loads((folder / 'people.json').read_bytes())
    rows = json.loads((folder / 'people-detections.json').read_bytes())
    count = shot['end'] - shot['first']
    if (len(rows) != count or manifest['frames'] != count or manifest.get('cut_frames')
            or any(manifest[k] != data[k] for k in ('width','height'))
            or abs(float(manifest['fps'])-data['fps']) > .001):
        return
    ids = {str(value) for t in manifest['tracks'] if str(t['id']) in set(map(str, actor['source_person_ids']))
           for value in t['source_ids']}
    event = shot['occlusion_relink']['inferred_partner']
    evidence = _paired_boxes(rows, ids, event, set(shot.get('repeated_exposures', ())),
                         data['width'], data['height'], data['fps'])
    if evidence is not None and _reach(folder,actor,event,rows,ids,evidence,data['fps']):
        return evidence


def _consistent(d, result, evidence, fps, *, reject=None):
    """Do not change the crossing order, elevate the feet or flatten the original path."""
    p, original, dx = (result['p'], result['original'], result['dx'])
    shift = np.column_stack((p[:, :2], np.zeros(len(p))))
    dz = -d['cam'][:, :3, 2]
    before = d['2_hips'] - d['1_hips']
    depth = np.sum(before * dz, axis=1)
    changed = np.sum((before - shift) * dz, axis=1)
    if (not np.isfinite(result['va']).all() or not np.isfinite(p).all() or not np.isfinite(dx).all()
            or np.any(np.sign(original) != np.sign(dx)) or np.any(np.sign(depth) != np.sign(changed))
            or np.max(np.abs(p[[0,-1]])) > 1.e-7 or np.min(result['pair']) < .002
            or np.max(np.linalg.norm(shift,axis=1)) > .39
            or np.max(np.linalg.norm(np.diff(shift,axis=0),axis=1))*fps > 1.24
            or np.max(abs(np.diff(p[:,2:],axis=0)))*fps > 5.0):
        return False
    old_angle, new_angle = [np.unwrap(np.arctan2(delta[:, 1], delta[:, 0])) for delta in (before, before - shift)]
    if (np.max(abs(old_angle-new_angle)) > .65 or np.max(abs(np.diff(new_angle)))*fps > 11.
            or np.sum(abs(np.diff(new_angle))) > 1.14*np.sum(abs(np.diff(old_angle)))+.05):
        return False
    ix = evidence[1::3, 0].astype(int)
    def error(values):
        return np.abs(values[ix] - evidence[1::3, 1])
    scale = np.median(np.abs(evidence[:, 1]))
    if (not np.mean(error(dx)) < .85*np.mean(error(original)) or error(dx).max() > .62*scale
            or np.median(result['dist']) >= .75*np.median(result['original_gap'])):
        return False
    # Reject a solution that substitutes a frozen pose or adds visible joint reversals.
    tags = result['tags']
    for target in (0,4,5,15,16,17,18,19):
        def screen(v):
            point = v[:, tags == target].mean(axis=1) - d['cam'][:, :3, 3]
            uv = np.einsum('ni,nij->nj', point, d['cam'][:, :3, :2])
            return uv * d['proj'][:, 0, 0, None] / np.sum(point * dz, axis=1)[:, None]
        u, v = map(screen, (result['baseline'], result['va']))
        if np.max(np.ptp(v,axis=0)) < .57*np.max(np.ptp(u,axis=0)):
            return False
        last, now = [np.linalg.norm(np.diff(q, axis=0, n=2), axis=1) for q in (u, v)]
        if np.percentile(now,95) > 1.12*np.percentile(last,95)+.001 or now.max() > 1.12*last.max()+.002:
            if reject is not None:
                reject.append('projection_acceleration')
            return False
    return True


def _guarded_fit(d, tags, fps, evidence, repeat):
    """Never replace an already acceptable solution or relax a guard."""
    failed = []
    result = _fit(d, tags, fps, 480.0, evidence, repeat)
    if _consistent(d, result, evidence, fps, reject=failed):
        return result
    if failed == ['projection_acceleration']:
        retry = _fit(d, tags, fps, 480.0, evidence, repeat, damp_spikes=True)
        if _consistent(d, retry, evidence, fps):
            return retry


def _reach(folder, actor, event, rows, ids, samples, fps):
    """A sustained, measured arm reach into the upper part of the second detection."""
    sources = actor['source_person_ids']
    if len(sources) != 1 or not str(sources[0]).isdigit():
        return False
    with np.load(folder/f'person-{sources[0]}-source-pose.npz',allow_pickle=False) as f:
        points = f['keypoints']
        valid = f['measured_joints']
        clock = f['decoded_source_frames']
    if (points.shape != (len(rows),17,3) or valid.shape != points.shape[:2]
            or not np.array_equal(clock,np.arange(len(rows)))):
        return False
    for side in (0,1):
        support = []
        joints = np.array([5, 7, 9]) + side
        for i,(offset,_) in enumerate(samples):
            if i%3 == 1:
                continue
            t = event['first'] + int(offset)
            chain = points[t, joints]
            if not valid[t,joints].all() or np.min(chain[:,2]) < .6 or not np.isfinite(chain).all():
                continue
            box, = [q['box'] for q in rows[t] if str(q['id']) not in ids and q['confidence'] >= 0.35]
            x0, y0, x1, y1 = box
            shoulder, elbow, wrist = chain[:, :2]
            if (x0 < wrist[0] < x1 and y0 < wrist[1] < y0+.40*(y1-y0)
                    and abs(shoulder[0]-wrist[0]) > .38*(x1-x0)
                    and abs(elbow[0]-wrist[0]) < abs(shoulder[0]-wrist[0])
                    and wrist[1] < shoulder[1]+.05*(y1-y0)):
                support.append(t)
        if len(support) >= 4 and np.ptp(support) >= .35*fps:
            return True
    return False


_MARK = 'octap_inferred_contact'
_TAGS = {'hips':0, 'left_thigh':1, 'right_thigh':2, 'left_shin':4, 'right_shin':5,
         'chest':6, 'upper_chest':9, 'head':15, 'left_upper_arm':16, 'right_upper_arm':17,
         'left_forearm':18, 'right_forearm':19}
_BONES = ('hips', 'spine', 'left_upper_arm', 'right_upper_arm', 'left_forearm', 'right_forearm')


def _reference(rig):
    if (rig.type != 'ARMATURE' or rig.get('octap_block_preset') != 'REFERENCE'
            or rig.get('octap_previs_character_family') != 'BLOCK' or rig.get('octap_custom_character')
            or rig.library or rig.parent or rig.constraints or any(b.constraints for b in rig.pose.bones)
            or not rig.animation_data or not rig.animation_data.action
            or rig.animation_data.nla_tracks or rig.animation_data.drivers):
        return
    bodies = [obj for obj in rig.children_recursive if obj.type == 'MESH' and obj.find_armature() == rig]
    if len(bodies) != 1 or any(mod.type != 'ARMATURE' for mod in bodies[0].modifiers):
        return
    body = bodies[0]
    if body.data.shape_keys or body.library:
        return
    labels = np.array([_TAGS[body.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name]
                       for v in body.data.vertices])
    if set(labels) != set(_TAGS.values()):
        return
    return (body, labels, [tuple(face.vertices) for face in body.data.polygons])


def _surface(obj, graph):
    current = obj.evaluated_get(graph)
    vertices = np.empty((len(current.data.vertices), 3), np.float32)
    current.data.vertices.foreach_get('co', vertices.ravel())
    world = np.array(current.matrix_world)
    return vertices @ world[:3, :3].T + world[:3, 3]


def _read(context, members, camera, first, count, keys, size):
    scene = context.scene
    result = {}
    def append(key, x):
        result.setdefault(key, []).append(x)
    locked = None
    for frame in range(first,first+count):
        scene.frame_set(frame)
        live = [rig for rig in members if not rig.hide_render and rig.visible_get()]
        pair = {str(rig.get('octap_previs_actor')): rig for rig in live}
        if len(live)!=2 or set(pair)!=set(keys):
            return
        rigs = tuple((pair[k] for k in keys))
        if locked is None:
            locked = rigs
            ref = [_reference(rig) for rig in rigs]
            if (not all(ref) or not np.array_equal(ref[0][1],ref[1][1]) or ref[0][2] != ref[1][2]):
                return
            anim = rigs[0].animation_data
            action = anim.action
            if (action.library or action.get(_MARK) or action.users-int(action.use_fake_user)>1
                    or len(action.slots)!=1 or len(action.layers)!=1 or not anim.action_slot
                    or len(action.layers[0].strips)!=1 or rigs[0].get('octap_sparse_action')
                    or any(rigs[0].pose.bones[name].rotation_mode!='QUATERNION' for name in _BONES)):
                return
            # An inserted interior key on an artist's Bezier curve can change unrelated handles.
            bag = action.layers[0].strips[0].channelbag(anim.action_slot)
            paths = {rigs[0].pose.bones[b].path_from_id('rotation_quaternion') for b in _BONES}
            if not bag or any(fc.modifiers or fc.lock or fc.mute
                    or any(p.interpolation not in {'LINEAR','CONSTANT'} for p in fc.keyframe_points)
                    for fc in bag.fcurves if fc.data_path in paths or fc.data_path=='delta_location'):
                return
        if rigs!=locked or any(body.hide_render or not body.visible_get() for body,_,_ in ref):
            return
        graph = context.evaluated_depsgraph_get()
        append('cam', np.array(camera.matrix_world))
        append('proj', np.array(camera.calc_matrix_camera(graph, x=size[0], y=size[1])))
        for i,rig in enumerate(rigs,1):
            append(f'v{i}', _surface(ref[i - 1][0], graph))
            for name in (*_BONES,'left_hand','right_hand'):
                append(f'{i}_{name}', (rig.matrix_world @ rig.pose.bones[name].head)[:])
    d = {k: np.array(v) for k, v in result.items()}
    if not all(np.isfinite(x).all() for x in d.values()):
        return
    for i in (1,2):
        depth = np.sum((d['cam'][:, :3, 3] - d[f'{i}_hips']) * d['cam'][:, :3, 2], axis=1)
        if depth.min() < .95:
            return
    return (d, locked, ref)


def _write(rig, scene, first, p, d):
    from mathutils import Quaternion, Vector
    def turn(axis, angle):
        return Quaternion(Vector(axis).normalized(), float(angle))
    keys = []
    for t,row in enumerate(p):
        frame = first + t
        scene.frame_set(frame)
        angles = {'hips':turn((0,0,1),row[6]),
                  'spine':turn(np.cross([0,0,1],d['cam'][t,:3,0]),row[9])}
        for side,label in enumerate(('left','right')):
            s, e, w = [d['1_' + label + '_' + k][t] for k in ('upper_arm', 'forearm', 'hand')]
            angles[label + '_forearm'] = turn(np.cross(e - s, w - e), row[2 + side])
            angles[label+'_upper_arm'] = (turn((0,0,1),row[7+side])
                                            @turn(np.cross(e-s,[0,0,-1]),row[4+side]))
        changes = []
        for name,q in angles.items():
            bone = rig.pose.bones[name]
            world = (rig.matrix_world @ bone.matrix).to_quaternion()
            quat = bone.rotation_quaternion.copy()
            if np.any(row):
                quat = quat @ world.inverted() @ q @ world
            if bone.rotation_quaternion.dot(quat)<0:
                quat.negate()
            changes.append((bone, quat))
        keys.append((frame, rig.delta_location + Vector((row[0], row[1], 0.0)), changes))
    for frame,location,changes in keys:
        rig.delta_location = location
        rig.keyframe_insert('delta_location', frame=frame)
        for bone,quat in changes:
            bone.rotation_quaternion = quat
            bone.keyframe_insert('rotation_quaternion', frame=frame)
    ad = rig.animation_data
    bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot)
    paths = {rig.pose.bones[name].path_from_id('rotation_quaternion') for name in _BONES}
    for curve in bag.fcurves:
        if curve.data_path == 'delta_location' or curve.data_path in paths:
            for point in curve.keyframe_points:
                if first <= point.co.x < first+len(p)-1:
                    point.interpolation = 'LINEAR'


def _validate(context, d, ref, first, predicted):
    from mathutils.bvhtree import BVHTree
    body, labels, faces = ref[0]
    head = labels == 15
    def group(i):
        return 0 if labels[i] in (6, 9) else int(labels[i])
    part = [group(face[0]) for face in faces]
    adjacent = {(0, 1), (0, 2), (0, 15), (0, 16), (0, 17), (1, 4), (2, 5), (16, 18), (17, 19)}
    def tree(x):
        return BVHTree.FromPolygons(x.tolist(), faces)
    for t,estimate in enumerate(predicted):
        context.scene.frame_set(first + t)
        graph = context.evaluated_depsgraph_get()
        edited = _surface(body, graph)
        compressed = np.vstack((edited[~head], edited[head].mean(axis=0)))
        if (not np.isfinite(edited).all() or abs(compressed-estimate).max() > .00008
                or abs(_surface(ref[1][0],graph)-d['v2'][t]).max() > 1.e-6):
            return False
        actual = tree(edited)
        if actual.overlap(tree(d['v2'][t])):
            return False
        for x,y in actual.overlap(actual):
            pair = tuple(sorted((part[x], part[y])))
            if pair[0]!=pair[1] and pair not in adjacent:
                return False
    return True


def _restore(token):
    import bpy
    rig, old, slot, values, trial = token
    ad = rig.animation_data
    ad.action = old
    ad.action_slot = slot
    rig.delta_location = values[0]
    for name,q in zip(_BONES,values[1:]):
        rig.pose.bones[name].rotation_quaternion = q
    if not trial.users:
        bpy.data.actions.remove(trial)


def rollback(context, undo):
    """Revert only this transaction before any subsequent take changes."""
    if not undo or any(not r.animation_data or r.animation_data.action!=trial for r,_,_,_,trial in undo):
        return False
    for token in reversed(undo):
        _restore(token)
    undo.clear()
    scene = context.scene
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
    return True


def _apply(context, rig, first, d, ref, result, undo):
    anim = rig.animation_data
    old, slot = (anim.action, anim.action_slot)
    values = [rig.delta_location.copy()] + [rig.pose.bones[k].rotation_quaternion.copy() for k in _BONES]
    trial = old.copy()
    token = (rig, old, slot, values, trial)
    committed = False
    try:
        trial.use_fake_user = False
        anim.action = trial
        anim.action_slot = trial.slots[0]
        _write(rig, context.scene, first, result['p'], d)
        if not _validate(context,d,ref,first,result['va']):
            return False
        trial[_MARK] = True
        if undo is not None:
            undo.append(token)
        committed = True
        return True
    finally:
        if not committed:
            _restore(token)


def finish(context, cast, data, *, undo=None):
    """After ordinary clearance and before key reduction, refine only an inferred take."""
    try:
        request = _request(data)
        if not request or (undo is not None and (not isinstance(undo,list) or undo)):
            return
        shot, actor, key, peer, lo, hi = request
        event = shot['occlusion_relink']['inferred_partner']
        evidence = _evidence(shot, actor, data)
        if evidence is None:
            return
        members = [(cam, r, s, a) for cam, r, s, a in cast if str(s['id']) == str(shot['id'])]
        targets = [rig for _, rig, _, a in members if a.get('inferred_partner_range') == [lo, hi] and str(a['id']) == key]
        if len(targets)!=1 or len({row[0] for row in members})!=1:
            return
        camera = members[0][0]
        if camera.data.type != 'PERSP' or camera.data.sensor_fit not in {'HORIZONTAL','AUTO'}:
            return
        scene = context.scene
        first = shot['first'] + lo + 1
        current = (scene.frame_current, scene.frame_subframe)
        fps = float(data['fps'])
        try:
            sample = _read(context,[row[1] for row in members],camera,first,hi-lo,
                           (key,peer),(data['width'],data['height']))
            if not sample:
                return
            d, rigs, ref = sample
            if rigs[0]!=targets[0]:
                return
            repeat = {x - lo for x in shot.get('repeated_exposures', ()) if lo <= x < hi}
            # Normalize all pixel residuals to a common image width; source errors use native pixels.
            normalized = evidence.copy()
            normalized[:, 1] *= 960.0 / data['width']
            result = _guarded_fit(d, ref[0][1], fps, normalized, repeat)
            if result is None:
                return
            if not _apply(context,rigs[0],first,d,ref,result,undo):
                return
            held = evidence[1::3]
            ix = held[:, 0].astype(int)
            def error(field):
                return float(np.mean(abs(result[field][ix] * data['width'] / 960.0 - held[:, 1])))
            return dict(shot=str(shot['id']),actor=key,partner=peer,first=first,last=first+hi-lo-1,
                        method='inferred_contact',source_samples=len(evidence),
                        held_before_px=error('original'),held_after_px=error('dx'))
        finally:
            scene.frame_set(current[0], subframe=current[1])
    except (OSError,TypeError,KeyError,IndexError,AttributeError,ValueError,RuntimeError,ArithmeticError):
        return

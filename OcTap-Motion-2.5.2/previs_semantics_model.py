"""Local Qwen video-language inference in the optional component's own process."""
import json
import os
from pathlib import Path
import sys
import time

if __package__:
    from . import previs_shot_world as world
    from .previs_vehicle_framing import mentions_vehicle, read_vehicle_view, VEHICLE_PROMPT
    from .compute_devices import optional_bf16_resources, optional_cuda_failure
else:
    # The isolated model worker starts with -I, which omits its script's directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import previs_shot_world as world
    from previs_vehicle_framing import mentions_vehicle, read_vehicle_view, VEHICLE_PROMPT
    from compute_devices import optional_bf16_resources, optional_cuda_failure

POSTURES = {'standing', 'seated', 'lying', 'crouching', 'unknown'}
ROLES = {'left', 'middle', 'right', 'unknown'}


def parse_answer(text):
    value = text.strip()
    if value.startswith('```') and value.endswith('```'):
        value = value.split('\n', 1)[-1].rsplit('```', 1)[0]
    try:
        rows = json.loads(value)
    except ValueError:
        return None
    return rows


def held_items(answer):
    if not isinstance(answer,list):
        return []
    items=[]
    for entry in answer[:8]:
        if not isinstance(entry,dict):
            continue
        thing=entry.get('item')
        side=entry.get('position')
        if (not isinstance(thing,str) or not 1<=len(thing.strip())<=48
                or any(c in thing for c in ('\\','/','<','>','\n'))
                or not isinstance(side,str) or side not in ROLES):
            continue
        hand=entry.get('hand')
        if hand not in ('left','right','both'):
            hand='unknown'
        items.append(dict(position=side,hand=hand,actions=['holding '+thing.strip()]))
    return items


def subjects(rows):
    if not isinstance(rows, list):
        return []
    items = []
    for row in rows[:6]:
        if not isinstance(row, dict):
            continue
        side, posture = row.get('position'), row.get('posture')
        if isinstance(side, str) and isinstance(posture, str) and side in ROLES and posture in POSTURES:
            item = dict(position=side, posture=posture)
            actions = row.get('actions')
            if isinstance(actions, list) and len(actions) == 3 and all(isinstance(a, str) and len(a) <= 64 for a in actions):
                item['actions'] = actions
            items.append(item)
    return items


def continuity(answer, window, frames):
    if not isinstance(answer, dict):
        return None
    labels = answer.get('foreground_ids')
    same = answer.get('same_place')
    if (not isinstance(labels, list) or len(labels) != len(window)
            or not all(label in ('A', 'B', 'C', 'unknown') for label in labels)
            or same not in ('yes', 'no', 'unknown')):
        return None
    # IDs in separate questions have no shared meaning.
    return dict(shots=window, frames=frames, local_foreground_labels=labels, same_place=same)


def temporal_observations(answer, frames):
    if not isinstance(answer, list):
        return []
    result = []
    for row in answer:
        if not isinstance(row, dict) or type(row.get('frame')) is not int or row['frame'] not in frames:
            continue
        people = []
        raw_people = row.get('people', [])
        if not isinstance(raw_people, list):
            continue
        for person in raw_people[:6]:
            if (isinstance(person, dict) and person.get('posture') in POSTURES
                    and person.get('position') in ROLES):
                people.append({k:person[k] for k in ('position','posture')})
        if people and not any(r['frame'] == row['frame'] for r in result):
            result.append(dict(frame=row['frame'],people=people))
    return sorted(result,key=lambda row:row['frame'])


def run(component, directory):
    resources={}
    try:
        _observe(component,directory,resources)
    except RuntimeError as error:
        reason=optional_cuda_failure(error)
        if not reason:raise
        result=dict(state='unavailable',reason=reason,resources=resources,fallback='without_language_observations')
        (directory/'observations.json').write_text(json.dumps(result),encoding='utf8')


def _observe(component, directory, resources):
    # Isolate the optional libraries from Motion's pose, camera and Blender environments.
    if (component / 'lib').is_dir():
        sys.path.insert(0, str(component / 'lib'))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    if __package__:
        from .diagnostic_performance import measured
    else:
        from diagnostic_performance import measured
    import cv2
    from PIL import Image
    import torch
    output = directory / 'observations.json'

    def save(result):
        output.write_text(json.dumps(result, allow_nan=False), encoding='utf8')

    with measured(directory, 'Qwen 加载') as stats:
        reason,device=optional_bf16_resources(torch,7)
        resources.update(device)
        stats.update(device, startup_free_mib=device.get('free_mib',0))
        if reason:
            stats['skip_reason']=reason
            save(dict(state='unavailable', reason='gpu-memory' if reason=='insufficient_vram' else reason,
                      resources=resources, fallback='without_language_observations'))
            return
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        model_path = component / 'model'
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True, min_pixels=56*56, max_pixels=560*336)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_path), local_files_only=True,
                use_safetensors=True, attn_implementation='sdpa', dtype=torch.bfloat16,
                device_map={'': 0}, quantization_config=quant).eval()
    request = json.loads((directory / 'input.json').read_text(encoding='utf8'))
    cap = cv2.VideoCapture(request['source'])
    shots, comparisons = [], []

    question_index = 0

    def ask(pics, prompt, limit, *, fps=None):
        nonlocal question_index
        question_index += 1
        with measured(directory, 'Qwen 提问') as stats:
            stats.update(question=question_index, frames=len(pics), frame_sequence=fps is not None)
            return infer(pics, prompt, limit, fps=fps)

    def infer(pics, prompt, limit, *, fps=None):
        visual = [{'type':'image','image':p} for p in pics] if fps is None else [{'type':'video'}]
        content = visual + [{'type':'text','text':prompt}]
        text = processor.apply_chat_template([{'role':'user','content':content}], tokenize=False, add_generation_prompt=True)
        if fps is None:
            batch = processor(text=[text], images=pics, return_tensors='pt')
        else:
            import numpy as np
            processor.video_processor.size={'shortest_edge':56*56,'longest_edge':560*336}
            batch = processor(text=[text], videos=[np.stack([np.asarray(p) for p in pics])],
                              fps=fps, do_sample_frames=False, return_tensors='pt')
        batch = batch.to('cuda:0')
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=limit)
        decoded = processor.decode(generated[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
        return parse_answer(decoded)

    def images(frames):
        pics = []
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame-1)
            ok, bgr = cap.read()
            if not ok:
                return []
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.thumbnail((560,560), Image.Resampling.LANCZOS)
            pics.append(image)
        return pics

    try:
        if request.get('kind')=='vehicle_components':
            if __package__:
                from .previs_vehicle_identity import observe_components
            else:
                from previs_vehicle_identity import observe_components
            save(observe_components(request,cap,ask))
            return
        for shot in request['shots']:
            pics = images(shot['frames'])
            if not pics:
                continue
            prompt = (f"Original frames {shot['frames']}. Describe clearly visible main people. "
                      'Return a JSON array of objects with position (left/middle/right/unknown) and '
                      'posture (standing/seated/crouching/lying/unknown) and actions (three short phrases '
                      'for beginning/middle/end when visible, including objects actually touched). Use unknown for a detail close-up, '
                      'occlusion or changing posture. Use [] when there is no observable person.')
            start = time.monotonic()
            answer = ask(pics, prompt, 180)
            row = dict(shot=shot['id'], frames=shot['frames'])
            group = shot.get('source_group')
            if group:
                row['source_group'] = group
            if isinstance(answer, list):
                row['subjects'] = subjects(answer)
            timing = f"Original frames {shot['frames']} in time order. "
            layout = world.layout(ask(pics, timing + world.LAYOUT_PROMPT, 175))
            cast_prompt = timing + world.CAST_PROMPT
            if group and group['smaller_faces']:
                cast_prompt += (' A local face tracker also found many persistent smaller faces distributed '
                                'across this shot. Inspect the background. Group indistinct people into one '
                                'crowd entry and use a short description for the foreground person.')
            cast_answer = ask(pics, cast_prompt, 420)
            inventory = world.cast(cast_answer)
            if (inventory and len(inventory['entities']) >= 2
                    and not (isinstance(cast_answer, dict) and isinstance(cast_answer.get('relations'), list))):
                ids = [[e['id'], e['description']] for e in inventory['entities']]
                evidence = ask(pics, timing + 'Use only the following observed IDs and descriptions: '
                               + json.dumps(ids, ensure_ascii=False)
                               + '. Return {"relations":[["id","relation","id"]]} for visible in_front_of, '
                               'behind, occludes, beside, holds or touches relationships. If unclear return '
                               '{"relations":[]}. Do not add people or objects.', 180)
                if isinstance(evidence, dict):
                    source_rows = cast_answer['entities'] if isinstance(cast_answer, dict) else cast_answer
                    inventory = world.cast(dict(entities=source_rows, relations=evidence.get('relations')))
            if layout is not None:
                row['layout'] = layout
                row['background_motion'] = world.background_motion(pics)
                pairs = row['background_motion']
                if (len(pairs) >= 2 and all(max(map(abs,p['shift_xy'])) < .004 and
                        abs(p['scale']-1) < .004 and abs(p['roll_degrees']) < .2 for p in pairs)):
                    row['background_motion_summary'] = 'approximately_stationary_across_samples'
            if inventory is not None:
                row.update(inventory)
            if (not inventory or not inventory['entities'] or group and group['smaller_faces']
                    or not any(e['role']=='prop' for e in inventory['entities']) and len(inventory['entities'])>1):
                check = world.inventory_parts(ask(pics, timing + world.INVENTORY_PROMPT, 145))
                if check:
                    row['inventory_check'] = check
                    world.supplement_inventory(row, check)
            if mentions_vehicle(row) and (layout or {}).get('space') != 'vehicle_interior':
                vehicle = read_vehicle_view(ask(pics, timing + VEHICLE_PROMPT, 120))
                if vehicle:
                    row['vehicle_view'] = vehicle
            people = [e for e in row.get('entities',[]) if e['role'] in ('principal','supporting')]
            depth_edges = [r for r in row.get('relations',[]) if r['relation'] in ('behind','in_front_of','occludes')]
            if len(people)==2 and depth_edges:
                face_order = world.check_face_order(cap, shot['frames'], people)
                if face_order:
                    row['face_scale_order'] = face_order
                    for edge in depth_edges:
                        a,b = edge['subject'],edge['object']
                        if edge['relation']=='behind': a,b=b,a
                        if a==face_order['smaller'] and b==face_order['larger']:
                            row.setdefault('disputed_relations',[]).append(edge)
                            row['relations'].remove(edge)
            # Only revisit an ambiguous temporal observation. Use a sequence decoded
            # inside this cut and retain the exact original frame numbers in the result.
            missing_pose=any(p.get('posture')=='unknown' for p in row.get('subjects',[]))
            occlusion=any(r['relation']=='occludes' for r in row.get('relations',[]))
            if layout is None or layout['camera']=='unknown' or (missing_pose and occlusion):
                frames=shot['frames']
                rate=cap.get(cv2.CAP_PROP_FPS)
                if rate>0 and frames[-1]-frames[0]>=7:
                    center=frames[len(frames)//2]
                    half=max(4,round(rate))
                    lo,hi=max(frames[0],center-half),min(frames[-1],center+half)
                    indices=sorted({round(lo+i*(hi-lo)/7) for i in range(8)})
                    clip=images(indices)
                    if len(clip)==8:
                        question=prompt if missing_pose and occlusion and layout else world.LAYOUT_PROMPT
                        extra=ask(clip,question,180,fps=7*rate/(hi-lo))
                        row['video_check']=dict(frames=indices)
                        if question==prompt and isinstance(extra,list):
                            row['video_check']['subjects']=subjects(extra)
                        elif question==world.LAYOUT_PROMPT:
                            temporal=world.layout(extra)
                            if temporal:
                                row['video_check']['layout']=temporal
                                if layout is None:row['layout']=temporal
                                else:
                                    for key in ('camera','angle','framing','setting','space','ceiling','far_boundary'):
                                        if layout[key]=='unknown':layout[key]=temporal[key]
            if len(row) > 2:
                if request.get('held_items'):
                    question=(timing+'Only report movable objects visibly grasped or passed by a person. '
                              'Exclude clothing, other people, fixtures, objects merely nearby and guesses. '
                              'Return [] if absent. Otherwise return one JSON array entry per held object '
                              'with item (color and short English noun), position (holder on screen: '
                              'left/middle/right/unknown), hand (anatomical left/right/both/unknown).')
                    row['held_items']=held_items(ask(pics,question,210))
                timeline = shot.get('temporal_frames', [])
                if len(timeline) > 4:
                    observations = []
                    for begin in range(0,len(timeline),4):
                        frames = timeline[begin:begin+4]
                        sequence = images(frames)
                        if len(sequence) != len(frames):
                            continue
                        question = (f'These are original video frames {frames}, in order. Inspect EACH frame separately. '
                            'Include partially visible people and a person lying on the ground. Do not count the same '
                            'person in different images as extra people. Return a JSON array, one object per image: '
                            '{"frame":integer,"people":[{"position":"left/middle/right/unknown",'
                            '"posture":"standing/seated/crouching/lying/unknown"}]}. '
                            'Use unknown when posture is obscured. Do not invent an off-screen person.')
                        observations.extend(temporal_observations(ask(sequence,question,280),frames))
                    row['temporal_observations'] = observations
                row['inference_s'] = round(time.monotonic()-start, 3)
                shots.append(row)
        middle = {s['id']: s['frames'][len(s['frames'])//2] for s in request['shots']}
        for window in request['windows']:
            frames = [middle[s] for s in window]
            pics = images(frames)
            if not pics:
                continue
            prompt = (f"Original frames {frames} in order. Identify the main foreground person in each shot. "
                      "Use A, B, C or unknown. Reuse letters only for faces or other distinctive evidence. "
                      "Use unknown for detail inserts or an ambiguous group. Does the physical location stay the same "
                      "in all views? Look for fixed landmarks. Return one JSON object with foreground_ids (one letter "
                      "per image) and same_place (yes/no/unknown).")
            candidate = continuity(ask(pics, prompt, 80), window, frames)
            if candidate is not None:
                comparisons.append(candidate)
    finally:
        cap.release()
    save(dict(state='observed' if shots or comparisons else 'unavailable', model='Qwen2.5-VL-7B-Instruct',
              input='ordered_frames', role='hypotheses', shots=shots, comparisons=comparisons,
              peak_vram_mib=round(torch.cuda.max_memory_allocated()/2**20)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))

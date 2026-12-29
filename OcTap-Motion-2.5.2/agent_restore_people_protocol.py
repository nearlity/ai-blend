"""Contracts for scene-local person review and reversible recovery."""
def array(item, low, high):
    return dict(type='array', items=item, minItems=low, maxItems=high)


frame = dict(type='integer', minimum=1)
box = array(dict(type='number'), 4, 4)
tag = dict(type='string', minLength=1, maxLength=96)
observation = dict(type='object', additionalProperties=False, required=['frame', 'box'],
                   properties=dict(frame=frame, box=box, label=tag))
posture = dict(type='string', enum=['upright', 'horizontal_head_left', 'horizontal_head_right'])
TOOLS = {
    'motion_review_missing_people': (
        '逐帧对照原片人物检测、Qwen 粗方位和现有角色相机投影。可补充原片像素 xyxy 实测框。候选保留观测来源。',
        dict(shot_id=tag, frames=array(frame, 1, 12), observations=array(observation, 0, 48))),
}
WRITE = {
    'motion_recover_person': (
        '同一个人在两到八帧的原片可见人体框（原图 xyxy），覆含需补回的区间。只创建可撤销的独立小人预览。'
        '横卧可指明头朝画面哪侧；缺少可复核的姿态观测会如实返回。',
        dict(shot_id=tag, observations=array(observation, 2, 8), posture=posture)),
}
REQUIRED = {'motion_review_missing_people': ['shot_id', 'frames'],
            'motion_recover_person': ['shot_id', 'observations', 'posture']}


def dispatch(name, context, shot, data, args):
    from . import agent_restore_people as people
    if name == 'motion_review_missing_people':
        return people.review(context, shot, data, args)
    if name == 'motion_recover_person':
        return people.recover(context, shot, data, args)
    raise ValueError('未知的人物复核操作')

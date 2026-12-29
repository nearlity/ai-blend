"""Editable meshes fitted to the bounds of a verified scene proxy."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def catalog():
    path = Path(__file__).with_name('assets') / 'set-parts-library.json'
    try:
        resource = json.loads(path.read_text('utf8'))
    except (OSError, ValueError):
        return {}
    return resource['parts'] if resource.get('schema') == 1 else {}


_NAMES = {
    'vehicle.sedan':'轿车 小汽车', 'vehicle.suv':'越野车 SUV', 'vehicle.pickup':'皮卡',
    'vehicle.van':'厢式车 面包车', 'vehicle.bus':'公交车 巴士', 'vehicle.truck':'卡车 货车',
    'vehicle.motorcycle':'摩托车', 'furniture.bed':'床', 'furniture.couch':'沙发',
    'furniture.armchair':'扶手椅', 'furniture.chair':'椅子', 'furniture.diningTable':'餐桌',
    'furniture.desk':'办公桌 书桌', 'furniture.stool':'凳子', 'furniture.shelf':'货架 书架',
    'furniture.filingCabinet':'文件柜', 'furniture.lamp':'台灯', 'furniture.door':'关门 门板',
    'furniture.doorOpen':'开门 门框', 'furniture.window':'窗户 窗框', 'furniture.fridge':'冰箱',
    'prop.lantern':'提灯', 'prop.tree':'树', 'prop.bush':'灌木', 'prop.rock':'石头',
    'prop.streetlightSingle':'路灯', 'prop.trashcan':'垃圾桶', 'prop.fence':'围栏',
    'prop.bench':'长椅', 'prop.crate':'木箱', 'prop.barrel':'桶',
    'env.carInterior.seat_base':'车内座面', 'env.carInterior.seat_back':'车内椅背',
    'env.carInterior.steering_wheel':'方向盘', 'env.schoolHallway.locker':'储物柜',
    'env.schoolHallway.door_leaf':'门扇', 'octap.vehicle.airport_tug':'机场牵引车',
    'octap.vehicle.cargo_trailer':'货运拖车', 'octap.prop.stone_pedestal':'石柱台',
    'octap.prop.square_lantern':'方灯',
}


def search(query=''):
    if not isinstance(query, str) or len(query) > 128:
        raise ValueError('请输入零件名称或分类')
    terms = query.casefold().split()
    results = []
    for key, part in catalog().items():
        aliases = _NAMES.get(key, '')
        group = '汽车 车辆' if key.startswith('vehicle.') else ''
        fields = [key, part['title'], part['category'], *part.get('detector_labels', []), aliases, group]
        haystack = ' '.join(fields).casefold()
        if all(term in haystack for term in terms):
            results.append(dict(id=key, title=part['title'], names=aliases, category=part['category'],
                                dimensions=part['dimensions'], forward=part.get('forward'),
                                faces=part['face_count']))
    return results


def geometry(key, size, quarter_turn):
    part = catalog().get(key)
    if not part:
        return None
    dims = np.asarray(part['dimensions'])
    rotated = dims[[1, 0, 2]] if quarter_turn % 2 else dims
    scale = np.asarray(size) / rotated
    if np.max(abs(scale / scale.mean() - 1.)) > .30:
        return None
    signs = ((1., 1.), (-1., 1.), (-1., -1.), (1., -1.))[quarter_turn]
    vertices, faces = [], []
    for mesh in part['meshes']:
        coords = np.asarray(mesh['vertices']).copy()
        if quarter_turn % 2:
            coords[:, :2] = coords[:, [1, 0]]
        coords[:, :2] *= signs
        coords[:, 2] -= dims[2] / 2
        offset = len(vertices)
        vertices.extend((coords * scale).tolist())
        faces.extend(tuple(offset + index for index in face) for face in mesh['faces'])
    return vertices, faces

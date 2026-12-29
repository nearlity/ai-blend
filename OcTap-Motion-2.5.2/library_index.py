"""Cached metadata search and bounded pages; never loads Motion or preview pixels."""
import json
import math
from pathlib import Path
from .storage import read_json

_cache = {}
_rules_cache = None


def rules(path=None):
    global _rules_cache
    target = Path(path) if path else Path(__file__).with_name('mixamo_rules.json')
    stamp = (str(target), target.stat().st_mtime_ns, target.stat().st_size)
    if _rules_cache is None or _rules_cache[0] != stamp:
        doc = read_json(target, {})
        if not isinstance(doc.get('rules'), list):
            raise ValueError('分类规则缺少 rules')
        _rules_cache = (stamp, doc)
    return _rules_cache[1]


def query_terms(query, rule_path=None):
    result = []
    for term in str(query).casefold().split():
        alternatives = {term}
        config=rules(rule_path)
        # Genre keywords infer membership; they are not synonyms of each other.
        for group, include_keywords in ((config['rules'], True),
                                        (config.get('genre_rules', []), False)):
            for rule in group:
                values = [rule['label'], rule['category']] + rule.get('synonyms', [])
                if include_keywords:
                    values += rule['keywords']
                aliases = {v.casefold() for v in values}
                if term in aliases:
                    alternatives.update(aliases)
        result.append(alternatives)
    return result


def invalidate(root=None):
    if root is None:
        _cache.clear()
    else:
        _cache.pop(str(Path(root).resolve()), None)


def snapshot(root):
    from . import asset_library
    base = Path(root).resolve()
    stamp = asset_library.index_token(base)
    key = str(base); old = _cache.get(key)
    if old and old['stamp'] == stamp:
        return old
    doc = asset_library._index(base)
    records = doc['assets']; rows = {}
    for identity, record in records.items():
        previous = old['rows'].get(identity) if old else None
        if previous and previous['record'] == record:
            rows[identity] = previous
            continue
        meta = record.get('metadata') or {}
        detail = meta.get('classification') or {}
        fps = float(record.get('fps') or 30)
        duration = float(record.get('duration', max(0, record.get('frame_count', 0)-1)/fps))
        rows[identity] = {'record': record, 'duration': duration,
            'asset_kind': str(record.get('asset_kind') or meta.get('asset_kind') or
                              ('pose' if record.get('source') == 'pose' or record.get('frame_count') == 1 else 'motion')).upper(),
            'category': str(record.get('category', detail.get('category', ''))),
            'motion_types': detail.get('motion_types',detail.get('matched_rules',[])),
            'loop': detail.get('loop'), 'in_place': detail.get('in_place', record.get('in_place')),
            'haystack': ' '.join([str(record.get('title','')), str(record.get('source','')),
                str(record.get('category','')), str(meta.get('source_pack','')),
                str(meta.get('description','')),str(meta.get('prompt','')),str(meta.get('provider','')),str(meta.get('source_id',''))] + list(record.get('tags',[]))).casefold()}
    value = {'stamp': stamp, 'rows': rows, 'reloads': (old['reloads']+1 if old else 1)}
    _cache[key] = value
    return value


def page(root, *, query='', category='ALL', motion_category='ALL', genre='ALL', asset_kind='ALL', favorites=False,
         movement='ALL', loop='ALL', duration_min=0, duration_max=0,
         sort='RECENT', page_number=0, page_size=8, usage=None):
    terms = query_terms(query); usage = usage or {}; selected = []
    for row in snapshot(root)['rows'].values():
        r = row['record']; kind = str(r.get('source','file')).upper()
        if category != 'ALL' and kind != category:continue
        if asset_kind != 'ALL' and row['asset_kind'] != str(asset_kind).upper():continue
        if genre != 'ALL' and row['category'] != 'Mixamo/'+genre:continue
        if motion_category != 'ALL' and row['category'].split('/')[-1] != motion_category and motion_category not in row['motion_types']:continue
        if favorites and not r.get('favorite'):continue
        if movement != 'ALL' and row['in_place'] is not (movement == 'IN_PLACE'):continue
        if loop != 'ALL' and row['loop'] is not (loop == 'YES'):continue
        if row['duration'] < duration_min or duration_max > 0 and row['duration'] > duration_max:continue
        if not all(any(term in row['haystack'] for term in choices) for choices in terms):continue
        selected.append(r)
    def order(r):
        recent = str(usage.get(r['id'], r.get('last_used_at', r.get('created_at',''))))
        return (not r.get('favorite', False), r['title'].casefold(), r['id']) if sort == 'NAME' else (
            not r.get('favorite', False), ''.join(chr(255-ord(c)) if ord(c)<256 else c for c in recent), r['id'])
    selected.sort(key=order)
    size = max(1, min(100, int(page_size))); total = len(selected)
    number = max(0, min(int(page_number), max(0, math.ceil(total/size)-1)))
    # Resolve and stat only the visible records, never all 3000 assets.
    from . import asset_library
    visible=[]
    cache_rows=snapshot(root)['rows']
    for record in selected[number*size:(number+1)*size]:
        cached=cache_rows[record['id']]
        if 'public' not in cached:
            cached['public']=asset_library._public(record,Path(root))
        visible.append(cached['public'])
    return {'total': total, 'page': number, 'pages': max(1, math.ceil(total/size)),
            'items': visible}

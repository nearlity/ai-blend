"""Pure maintenance decisions, independent of Blender and filesystem mutation."""


def best_quality(current, available):
    """Suggest an installed model; FREE deliberately remains a user's no-AI choice."""
    best = next((key for key in ('PRO', 'HIGH', 'FAST') if available.get(key)), None)
    rank = {'FREE': -1, 'FAST': 0, 'STANDARD': 0, 'AUTO': 1, 'HIGH': 1, 'PRO': 2}
    return best if best and current != 'FREE' and rank.get(current, -1) < rank[best] else None


def cleanup_plan(items):
    """Only unused explicitly owned IDs; never remap live source references."""
    removable = []
    seen = set()
    duplicate_bytes = 0
    for item in items:
        if (not item['owned'] or item['users'] or item.get('fake_user') or item.get('library')
                or item.get('dirty') or item.get('protected')):
            continue
        removable.append(item)
        digest = item.get('packed_hash')
        if digest and digest in seen:
            duplicate_bytes += item['bytes']
        if digest:
            seen.add(digest)
    return {'items': removable, 'count': len(removable),
            'bytes': sum(item['bytes'] for item in removable), 'duplicate_bytes': duplicate_bytes}

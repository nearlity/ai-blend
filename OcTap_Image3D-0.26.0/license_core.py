"""Small, dependency-free license transport, verification and protected storage.

No Blender API, network side effects on import, private signing key or bypass flag.
"""
import base64
import ctypes
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import re
import secrets
import ssl
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import date
from functools import lru_cache

PRODUCT = 'image_scene_builder'
CLIENT_VERSION = '0.22.7'
RELEASE_DATE = '2026-10-31'
ENDPOINT = 'https://dcbfbbjdaibbuxvnrlbh.supabase.co/functions/v1/image-scene-builder-license'
OFFLINE_SECONDS = 30 * 86400
MAX_RESPONSE = 1024 * 1024
MAX_CACHE = 64 * 1024
_CACHE_MAGIC = b'ISB-LICENSE-1\0'
_ENTROPY = b'Image Scene Builder license cache v1'
_DIGEST_INFO = bytes.fromhex('3031300d060960864801650304020105000420')
_CLAIM_KEYS = {'product', 'license_id', 'device_id', 'binding_id', 'plan',
               'max_devices', 'devices_used', 'updates_until', 'issued_at',
               'refresh_after', 'offline_until'}
MESSAGES = {
    'INVALID_REQUEST': '授权请求无效', 'INVALID_CODE': '激活码无效',
    'LICENSE_REVOKED': '此授权已停用', 'DEVICE_LIMIT': '设备名额已满',
    'DEVICE_REVOKED': '本机已解绑', 'UPDATE_EXPIRED': '此版本超出更新期限',
    'UNKNOWN_VERSION': '此版本尚未开放激活', 'RATE_LIMITED': '操作频繁，请稍后重试',
    'SERVICE_UNAVAILABLE': '暂时无法连接授权服务', 'INVALID_RESPONSE': '授权响应无效，请重试',
    'INVALID_TOKEN': '本地授权无效，请重新激活', 'OFFLINE_EXPIRED': '请联网更新授权',
    'LICENSE_INACTIVE': '请先激活 OcTap Image3D', 'CACHE_ERROR': '无法保存本机授权',
    'BUSY': '正在处理',
}


class LicenseError(ValueError):
    """Only a fixed, non-secret message can reach the UI or a diagnostic."""
    def __init__(self, code):
        self.code = code if code in MESSAGES else 'SERVICE_UNAVAILABLE'
        super().__init__(MESSAGES[self.code])


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _json(data):
    def invalid(_value):
        raise ValueError('nonfinite JSON value')
    return json.loads(data, object_pairs_hook=_unique_object, parse_constant=invalid)


def _b64(value, limit):
    if not isinstance(value, str) or not value or len(value) > limit or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError('invalid base64url')
    decoded = base64.urlsafe_b64decode(value + '=' * (-len(value) % 4))
    if base64.urlsafe_b64encode(decoded).decode().rstrip('=') != value:
        raise ValueError('noncanonical base64url')
    return decoded


def valid_uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, TypeError, AttributeError):
        return False


def valid_secret(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


@lru_cache(maxsize=1)
def public_key():
    try:
        value = _json(Path(__file__).with_name('license_public_key.json').read_text(encoding='utf-8-sig'))
        n, e = int.from_bytes(_b64(value['n'], 350), 'big'), int.from_bytes(_b64(value['e'], 8), 'big')
        if value['kty'] != 'RSA' or value['alg'] != 'RS256' or n.bit_length() != 2048 or e != 65537:
            raise ValueError('key format')
        if not isinstance(value['kid'], str) or len(value['kid']) > 80:
            raise ValueError('key id')
        return {'kid': value['kid'], 'n': n, 'e': e}
    except (OSError, ValueError, KeyError, TypeError):
        raise LicenseError('INVALID_TOKEN') from None


def validate_summary(value):
    """Normalize display data; this never grants access without a signed token."""
    if not isinstance(value, dict) or not valid_uuid(value.get('id')):
        raise LicenseError('INVALID_RESPONSE')
    plan, maximum, used = value.get('plan'), value.get('max_devices'), value.get('devices_used')
    if (plan not in {'basic', 'standard', 'pro', 'team'}
            or type(maximum) is not int or not 1 <= maximum <= 1000
            or type(used) is not int or not 0 <= used <= maximum
            or (plan != 'team' and maximum != {'basic': 1, 'standard': 2, 'pro': 3}[plan])):
        raise LicenseError('INVALID_RESPONSE')
    deadline = value.get('updates_until')
    try:
        if not isinstance(deadline, str) or date.fromisoformat(deadline).isoformat() != deadline:
            raise ValueError('date')
    except (ValueError, TypeError):
        raise LicenseError('INVALID_RESPONSE') from None
    return dict(id=value['id'], plan=plan, max_devices=maximum, devices_used=used, updates_until=deadline)


def validate_devices(value):
    if not isinstance(value, list) or len(value) > 1000:
        raise LicenseError('INVALID_RESPONSE')
    output, seen = [], set()
    for item in value:
        if (not isinstance(item, dict) or not valid_uuid(item.get('id')) or item['id'] in seen
                or not isinstance(item.get('name'), str) or len(item['name']) > 80
                or not isinstance(item.get('last_seen'), str) or len(item['last_seen']) > 40
                or type(item.get('is_current')) is not bool):
            raise LicenseError('INVALID_RESPONSE')
        name = ''.join(c for c in item['name'] if c.isprintable()).strip() or '电脑'
        output.append(dict(id=item['id'], name=name, last_seen=item['last_seen'], is_current=item['is_current']))
        seen.add(item['id'])
    return output


def verify_token(token, device_id, *, now=None, key=None, allow_expired=False, release_date=RELEASE_DATE):
    """Verify strict PKCS#1 v1.5 encoding before reading any entitlement."""
    try:
        key = public_key() if key is None else key
        if not isinstance(token, dict) or set(token) != {'kid', 'payload', 'signature'} or token['kid'] != key['kid']:
            raise ValueError('token format')
        if not valid_secret(device_id) or key['n'].bit_length() != 2048 or key['e'] != 65537:
            raise ValueError('key/device format')
        payload = _b64(token['payload'], 8192)
        signature = _b64(token['signature'], 350)
        if len(signature) != 256 or int.from_bytes(signature, 'big') >= key['n']:
            raise ValueError('signature length')
        encoded = pow(int.from_bytes(signature, 'big'), key['e'], key['n']).to_bytes(256, 'big')
        digest = _DIGEST_INFO + hashlib.sha256(token['payload'].encode('ascii')).digest()
        expected = b'\x00\x01' + b'\xff' * (256 - len(digest) - 3) + b'\x00' + digest
        if not hmac.compare_digest(encoded, expected):
            raise ValueError('signature')
        claims = _json(payload.decode('utf8'))
        if (not isinstance(claims, dict) or set(claims) != _CLAIM_KEYS
                or claims['product'] != PRODUCT or claims['device_id'] != device_id
                or not valid_uuid(claims['license_id']) or not valid_uuid(claims['binding_id'])):
            raise ValueError('claims identity')
        validate_summary(dict(claims, id=claims['license_id']))
        if claims['devices_used'] < 1:
            raise ValueError('empty lease')
        for field in ('issued_at', 'refresh_after', 'offline_until'):
            if type(claims[field]) is not int or not 0 <= claims[field] < 2**53:
                raise ValueError('timestamp')
        current = time.time() if now is None else now
        if (claims['issued_at'] > current + 300
                or not claims['issued_at'] <= claims['refresh_after'] <= claims['offline_until']
                or not 0 < claims['offline_until'] - claims['issued_at'] <= OFFLINE_SECONDS):
            raise ValueError('lease interval')
        if not allow_expired:
            if current >= claims['offline_until']:
                raise LicenseError('OFFLINE_EXPIRED')
            if release_date > claims['updates_until']:
                raise LicenseError('UPDATE_EXPIRED')
        return dict(claims)
    except LicenseError as exc:
        if exc.code in {'OFFLINE_EXPIRED', 'UPDATE_EXPIRED'}:
            raise
        raise LicenseError('INVALID_TOKEN') from None
    except (ValueError, KeyError, TypeError, OverflowError, UnicodeError):
        raise LicenseError('INVALID_TOKEN') from None


def normalize_code(value):
    if not isinstance(value, str):
        raise LicenseError('INVALID_CODE')
    value = ''.join(value.split()).upper()
    compact = value.replace('-', '')
    if not 16 <= len(value) <= 128 or not compact.startswith('ISB') or not re.fullmatch(r'[A-Z0-9-]+', value):
        raise LicenseError('INVALID_CODE')
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LicenseError('SERVICE_UNAVAILABLE')


def api_request(action, payload):
    if action not in {'activate', 'verify', 'list_devices', 'deactivate'}:
        raise LicenseError('INVALID_REQUEST')
    body = json.dumps(dict(payload, action=action, product=PRODUCT, client_version=CLIENT_VERSION),
                      ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
    if len(body) > 16384:
        raise LicenseError('INVALID_REQUEST')
    request = urllib.request.Request(ENDPOINT, data=body, method='POST', headers={
        'Content-Type': 'application/json', 'Accept': 'application/json',
        'Accept-Encoding': 'identity', 'User-Agent': 'ImageSceneBuilder/' + CLIENT_VERSION})
    opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    status = 200
    try:
        try:
            response = opener.open(request, timeout=12)
        except urllib.error.HTTPError as error:
            response, status = error, error.code
        with response:
            status = getattr(response, 'status', status)
            length = response.headers.get('Content-Length')
            if length is not None and (not length.isdigit() or int(length) > MAX_RESPONSE):
                raise LicenseError('INVALID_RESPONSE')
            raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise LicenseError('INVALID_RESPONSE')
        result = _json(raw.decode('utf8'))
        if not isinstance(result, dict) or type(result.get('ok')) is not bool:
            raise LicenseError('INVALID_RESPONSE')
        if not result['ok']:
            error = result.get('error')
            code = error.get('code') if isinstance(error, dict) else None
            raise LicenseError(code if code in MESSAGES else 'SERVICE_UNAVAILABLE')
        if not 200 <= status < 300:
            raise LicenseError('INVALID_RESPONSE')
        return result
    except LicenseError:
        raise
    except (urllib.error.URLError, OSError, TimeoutError):
        raise LicenseError('SERVICE_UNAVAILABLE') from None
    except (ValueError, TypeError, UnicodeError):
        raise LicenseError('RATE_LIMITED' if status == 429 else 'INVALID_RESPONSE') from None


def cache_path():
    base = os.environ.get('ISB_DATA_DIR')
    if not base:
        base = str(Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'ImageSceneBuilder')
    return Path(base) / 'licenses' / 'license.dat'


class _Blob(ctypes.Structure):
    _fields_ = [('size', ctypes.c_ulong), ('data', ctypes.POINTER(ctypes.c_ubyte))]


def _protect(data, decrypt=False):
    """User-scoped Windows DPAPI with explicit entropy and no UI prompts."""
    if os.name != 'nt':
        raise LicenseError('CACHE_ERROR')
    buffer = ctypes.create_string_buffer(data)
    entropy = ctypes.create_string_buffer(_ENTROPY)
    source = _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    extra = _Blob(len(_ENTROPY), ctypes.cast(entropy, ctypes.POINTER(ctypes.c_ubyte)))
    output = _Blob()
    crypt32 = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    operation.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob),
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_Blob)]
    operation.restype = ctypes.c_int
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    if not operation(ctypes.byref(source), None, ctypes.byref(extra), None, None, 1, ctypes.byref(output)):
        raise LicenseError('CACHE_ERROR')
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel32.LocalFree(output.data)


def read_cache():
    path = cache_path()
    try:
        if not path.exists():
            return {}
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CACHE:
            raise ValueError('cache file')
        data = path.read_bytes()
        if not data.startswith(_CACHE_MAGIC):
            raise ValueError('cache version')
        value = _json(_protect(data[len(_CACHE_MAGIC):], decrypt=True).decode('utf8'))
        if not isinstance(value, dict) or value.get('format') != 1:
            raise ValueError('cache format')
        return value
    except (OSError, ValueError, TypeError, UnicodeError):
        raise LicenseError('CACHE_ERROR') from None


def write_cache(value):
    path, temporary = cache_path(), None
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError('cache link')
        raw = json.dumps(dict(value, format=1), ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
        if len(raw) > MAX_CACHE // 2:
            raise ValueError('cache size')
        protected = _CACHE_MAGIC + _protect(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.license-', suffix='.tmp', dir=path.parent)
        temporary = Path(name)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(protected)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except (OSError, ValueError, TypeError, UnicodeError):
        raise LicenseError('CACHE_ERROR') from None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink(missing_ok=True)


def delete_cache():
    path = cache_path()
    try:
        if path.is_symlink():
            raise ValueError('cache link')
        path.unlink(missing_ok=True)
    except (OSError, ValueError):
        raise LicenseError('CACHE_ERROR') from None


def machine_identifier():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\Cryptography',
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            value, _kind = winreg.QueryValueEx(key, 'MachineGuid')
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    except (ImportError, OSError):
        pass
    return None


def device_identity(record=None):
    record = record or {}
    fallback = record.get('fallback_id')
    if not valid_uuid(fallback):
        fallback = str(uuid.uuid4())
    machine = machine_identifier() or fallback
    device_id = hashlib.sha256((PRODUCT + '\0' + machine).encode('utf8')).hexdigest()
    secret = record.get('device_secret')
    if not valid_secret(secret):
        secret = secrets.token_hex(32)
    return dict(device_id=device_id, fallback_id=fallback, device_secret=secret)


def device_name():
    return ''.join(c for c in platform.node() if c.isprintable()).strip()[:80] or '电脑'

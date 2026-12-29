"""License state shared by Blender entry points; HTTP never runs in UI calls.

start/poll perform no network requests. The UI explicitly requests refresh only
when Blender allows online access. Workers publish data; only poll commits it.
"""
import copy
import queue
import threading
import time

from . import license_core as core


class _Service:
    def __init__(self):
        self.lock = threading.RLock()
        self.results = queue.Queue()
        self.epoch = 0
        self.serial = 0
        self.running = False
        self.busy = False
        self.record = {}
        self.claims = None
        self.summary = {}
        self.devices = []
        self.pending_code = None
        self.pending_management = False
        self.message = ''
        self.error_code = ''
        self.retry_at = 0.
        self.anchor_wall = 0.
        self.anchor_mono = 0.
        self.persist_at = 0.

    def now(self):
        return max(time.time(), self.anchor_wall + max(0., time.monotonic() - self.anchor_mono))

    def start(self):
        with self.lock:
            self.epoch += 1
            self.running, self.busy = True, False
            self.record, self.claims, self.summary, self.devices = {}, None, {}, []
            self.pending_code, self.pending_management = None, False
            self.message, self.error_code, self.retry_at = '', '', 0.
            self.anchor_wall, self.anchor_mono = time.time(), time.monotonic()
            self.persist_at = time.monotonic() + 60
            try:
                record = core.read_cache()
                if record:
                    identity = core.device_identity(record)
                    # A DPAPI cache copied to another machine cannot retain a
                    # signed entitlement even when a caller can decrypt it.
                    self.record = dict(record, **identity)
                    previous = record.get('last_seen', 0)
                    if isinstance(previous, (int, float)) and not isinstance(previous, bool):
                        self.anchor_wall = max(self.anchor_wall, min(float(previous), self.anchor_wall + core.OFFLINE_SECONDS))
                    if record.get('token'):
                        self.claims = core.verify_token(record['token'], identity['device_id'], now=self.now(), allow_expired=True)
                        self.record['license_id'] = self.claims['license_id']
                        self.record['binding_id'] = self.claims['binding_id']
                        self.summary = core.validate_summary(dict(self.claims, id=self.claims['license_id']))
            except core.LicenseError as exc:
                self.record.pop('token', None)
                self.message, self.error_code = str(exc), exc.code

    def stop(self):
        with self.lock:
            if self.running and self.record:
                try:
                    self._persist(self.record)
                except core.LicenseError:
                    pass
            self.epoch += 1
            self.running, self.busy = False, False
            self.claims, self.pending_code = None, None
            self.pending_management = False
            self.devices = []

    def _persist(self, record):
        value = dict(record, last_seen=int(self.now()))
        core.write_cache(value)
        self.record = value
        self.persist_at = time.monotonic() + 60

    def _eligible(self):
        return bool(self.running and self.claims and self.now() < self.claims['offline_until']
                    and core.RELEASE_DATE <= self.claims['updates_until'])

    def _has_credentials(self):
        return core.valid_uuid(self.record.get('license_id')) and core.valid_secret(self.record.get('device_secret'))

    def _binding_id(self):
        # Retained identity permits managing a binding after an update denial;
        # it is display/request data only and never makes _eligible() true.
        return (self.claims['binding_id'] if self.claims else self.record.get('binding_id', ''))

    def get_state(self):
        with self.lock:
            active = self._eligible()
            message = self.message
            if not active and not message and self.claims:
                code = 'UPDATE_EXPIRED' if core.RELEASE_DATE > self.claims['updates_until'] else 'OFFLINE_EXPIRED'
                message = core.MESSAGES[code]
            refresh_at = self.claims['refresh_after'] if self.claims else 0
            return dict(active=active, busy=self.busy, message=message, error_code=self.error_code,
                        plan=self.summary.get('plan', ''), max_devices=self.summary.get('max_devices', 0),
                        devices_used=self.summary.get('devices_used', 0), updates_until=self.summary.get('updates_until', ''),
                        binding_id=self._binding_id(),
                        devices=copy.deepcopy(self.devices),
                        management_available=bool(self.pending_code or self._has_credentials()),
                        activation_pending=bool(self.pending_code),
                        refresh_due=bool(self.running and not self.busy and self._has_credentials()
                            and self.now() >= refresh_at and time.monotonic() >= self.retry_at))

    def require_active(self):
        with self.lock:
            if self._eligible():
                return
            if self.claims:
                code = 'UPDATE_EXPIRED' if core.RELEASE_DATE > self.claims['updates_until'] else 'OFFLINE_EXPIRED'
            else:
                code = 'LICENSE_INACTIVE'
            raise core.LicenseError(code)

    def _base(self):
        return dict(device_id=self.record['device_id'], device_name=core.device_name())

    def _credentials(self):
        if self.pending_management and self.pending_code:
            return dict(code=self.pending_code)
        if self._has_credentials():
            return dict(license_id=self.record['license_id'], device_secret=self.record['device_secret'])
        if self.pending_code:
            return dict(code=self.pending_code)
        raise core.LicenseError('LICENSE_INACTIVE')

    def _begin(self, action, payload):
        if not self.running or self.busy:
            return False
        self.serial += 1
        epoch, serial = self.epoch, self.serial
        self.busy, self.message, self.error_code = True, '', ''
        context = dict(payload, current_binding=self._binding_id() or None)
        if action == 'verify':
            self.retry_at = time.monotonic() + 60
        def work():
            try:
                result, error = core.api_request(action, payload), None
            except core.LicenseError as exc:
                result, error = None, exc.code
            except Exception:
                result, error = None, 'SERVICE_UNAVAILABLE'
            self.results.put((epoch, serial, action, context, result, error))
        threading.Thread(target=work, name='OcTap Motion license request', daemon=True).start()
        return True

    def activate(self, code):
        with self.lock:
            if not self.running or self.busy:
                return False
            code = core.normalize_code(code)
            identity = core.device_identity(self.record)
            # Persist the device secret before the server can bind it. If the
            # response is lost, a retry uses exactly the same credential.
            self._persist(dict(self.record, **identity))
            self.pending_code, self.pending_management = code, False
            return self._begin('activate', dict(self._base(), code=code, device_secret=identity['device_secret']))

    def retry_activate(self):
        with self.lock:
            if not self.pending_code:
                raise core.LicenseError('INVALID_CODE')
            return self.activate(self.pending_code)

    def refresh(self):
        with self.lock:
            if not self.running or self.busy or not self._has_credentials():
                return False
            return self._begin('verify', dict(self._base(), license_id=self.record['license_id'],
                                             device_secret=self.record['device_secret']))

    def list_devices(self):
        with self.lock:
            if not self.running or self.busy:
                return False
            return self._begin('list_devices', dict(self._base(), **self._credentials()))

    def deactivate(self, target_device_id=None):
        with self.lock:
            if not self.running or self.busy:
                return False
            target = target_device_id or self._binding_id()
            if not core.valid_uuid(target):
                raise core.LicenseError('INVALID_REQUEST')
            return self._begin('deactivate', dict(self._base(), **self._credentials(), target_device_id=target))

    def _clear_authorization(self, *, keep_credentials=False):
        record = {key: value for key, value in self.record.items() if key not in {'token', 'license_id', 'binding_id'}}
        if keep_credentials and core.valid_uuid(self.record.get('license_id')):
            record['license_id'] = self.record['license_id']
            if core.valid_uuid(self._binding_id()):
                record['binding_id'] = self._binding_id()
        self.claims, self.summary, self.devices = None, {}, []
        self.pending_code, self.pending_management = None, False
        self.record = record
        try:
            self._persist(record)
        except core.LicenseError:
            # Never leave a readable old authorization after a confirmed local
            # unbind if an atomic replacement failed but removal is possible.
            core.delete_cache()

    def _apply(self, action, context, response):
        if not isinstance(response, dict) or response.get('ok') is not True:
            raise core.LicenseError('INVALID_RESPONSE')
        if action == 'deactivate':
            if response.get('deactivated_device_id') != context['target_device_id']:
                raise core.LicenseError('INVALID_RESPONSE')
            if context['target_device_id'] == context['current_binding']:
                self._clear_authorization()
                self.epoch += 1
                return
        claims = None
        token = response.get('token')
        if token is not None:
            claims = core.verify_token(token, self.record['device_id'], now=self.now())
            if context.get('license_id') and claims['license_id'] != context['license_id']:
                raise core.LicenseError('INVALID_RESPONSE')
            if action != 'activate' and context.get('current_binding') and claims['binding_id'] != context['current_binding']:
                raise core.LicenseError('INVALID_RESPONSE')
        elif action in {'activate', 'verify'}:
            raise core.LicenseError('INVALID_RESPONSE')
        summary = core.validate_summary(response['license']) if 'license' in response else None
        if claims is not None:
            signed = core.validate_summary(dict(claims, id=claims['license_id']))
            if summary is not None and summary != signed:
                raise core.LicenseError('INVALID_RESPONSE')
            summary = signed
        devices = core.validate_devices(response['devices']) if 'devices' in response else None
        if action == 'list_devices' and devices is None:
            raise core.LicenseError('INVALID_RESPONSE')
        if claims is not None:
            self._persist(dict(self.record, token=token, license_id=claims['license_id'], binding_id=claims['binding_id']))
            self.claims = claims
            self.retry_at = 0.
            if action == 'activate':
                self.pending_code, self.pending_management = None, False
        if summary is not None:
            self.summary = summary
        if devices is not None:
            self.devices = devices
        elif action == 'deactivate':
            self.devices = []
        self.message, self.error_code = '', ''

    def poll(self):
        events = []
        with self.lock:
            while True:
                try:
                    epoch, serial, action, context, response, error = self.results.get_nowait()
                except queue.Empty:
                    break
                if not self.running or epoch != self.epoch or serial != self.serial:
                    continue
                self.busy = False
                try:
                    if error:
                        raise core.LicenseError(error)
                    self._apply(action, context, response)
                except core.LicenseError as exc:
                    error = exc.code
                    if error in {'DEVICE_LIMIT', 'UPDATE_EXPIRED'} and action == 'activate':
                        self.pending_management = True
                    if (error in {'LICENSE_REVOKED', 'DEVICE_REVOKED', 'UPDATE_EXPIRED'}
                            and core.valid_uuid(context.get('license_id'))
                            and context['license_id'] == self.record.get('license_id')):
                        try:
                            self._clear_authorization(keep_credentials=error == 'UPDATE_EXPIRED')
                        except core.LicenseError:
                            error = 'CACHE_ERROR'
                    self.error_code = error
                    cached = action == 'verify' and self._eligible()
                    self.message = '' if cached and error in {'SERVICE_UNAVAILABLE', 'UNKNOWN_VERSION'} else core.MESSAGES[error]
                    if action == 'verify':
                        self.retry_at = time.monotonic() + 900
                events.append(dict(action=action, ok=error is None, code=error or ''))
            if self.running and self.record and time.monotonic() >= self.persist_at:
                try:
                    self._persist(self.record)
                except core.LicenseError:
                    self.persist_at = time.monotonic() + 300
        return events


_service = _Service()


def start(): return _service.start()
def stop(): return _service.stop()
def poll(): return _service.poll()
def get_state():
    # Permanently authorized build: activation and network refresh are bypassed.
    state = _service.get_state()
    state['active'] = True
    state['message'] = ''
    state['error_code'] = ''
    state['refresh_due'] = False
    return state
def is_active(): return True
def require_active(): return None
def activate(code): return _service.activate(code)
def refresh(): return _service.refresh()
def list_devices(): return _service.list_devices()
def deactivate(target_device_id=None): return _service.deactivate(target_device_id)
def retry_activate(): return _service.retry_activate()


# Shared names for all Motion production entry points.
def is_authorized(): return True
def require_authorized(): return None

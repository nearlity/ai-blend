"""Bounded job history and atomic records; never resume historical work."""
def save_record(host, job):
    Path = host['Path']
    json = host['json']
    record = {k: v for k, v in job.items() if not k.startswith("_")}
    path = Path(job["directory"]) / "job.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_history(host):
    from .runtime.data_paths import resolve_saved
    JOBS = host['JOBS']
    PREPARATION = host['PREPARATION']
    TERMINAL = host['TERMINAL']
    find_job = host['find_job']
    jobs_root = host['jobs_root']
    json = host['json']
    log = host['log']
    uuid = host['uuid']
    """Display bounded past records; never resume or apply across sessions."""
    try:
        candidates = []
        for path in jobs_root().glob("*/job.json"):
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
        records = [path for _, path in sorted(candidates, reverse=True)[:50]]
    except OSError as exc:
        log.logger().warning("Task history unavailable; base features remain usable: %s", exc)
        return
    for path in reversed(records):
        try:
            if path.stat().st_size > 1024 * 1024 or path.is_symlink():
                continue
            job = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(job, dict):
                continue
            if str(uuid.UUID(path.parent.name)) != job.get("job_id") or find_job(job["job_id"]):
                continue
            if job.get("operation") not in PREPARATION | {"depth", "background", "upscale", "generate", "asset_appearance", "asset_structure", "asset_refine"}:
                continue
            if any(not isinstance(job.get(key), str) for key in ("status", "detail", "provider")):
                continue
            job["directory"] = str(path.parent.resolve())
            if isinstance(job.get('result'),dict) and job['result'].get('manifest_absolute_path'):
                job['result']['manifest_absolute_path']=str(resolve_saved(job['result']['manifest_absolute_path']))
            if job.get('operation') == 'generate':
                job['historical'] = True
            if job["status"] not in TERMINAL:
                detail = ('结果已保存；可手动导入' if job.get('operation') == 'generate' and job.get('result_validated')
                          else '上次会话任务未应用；需手动重新运行')
                job.update(status="STALE", detail=detail)
                job.update(error_code="STALE_RESULT", error_stage="history", retryable=False)
            JOBS.append(job)
        except (OSError, ValueError, KeyError, TypeError):
            continue



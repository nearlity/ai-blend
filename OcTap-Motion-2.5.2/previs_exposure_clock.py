"""Independent exposure-index analysis and original PTS playback for genuinely variable-rate video."""
from bisect import bisect_right
from fractions import Fraction
import math
import numpy as np


def _ffprobe_timeline(source, cancel):
    import json
    import shutil
    import subprocess

    decoder=shutil.which('ffprobe')
    if not decoder:
        raise ValueError('原片帧率变化，需要已安装的 PyAV 或 ffprobe 读取逐帧曝光')
    command=[decoder,'-v','error','-select_streams','v:0','-show_frames','-show_streams',
             '-show_entries','frame=pts,duration,pkt_duration:stream=time_base,start_pts,duration_ts',
             '-of','json',str(source)]
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        while True:
            cancel()
            try:
                output,errors=proc.communicate(timeout=.5)
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        proc.terminate()
        proc.communicate()
        raise
    if proc.returncode:
        raise ValueError('原片逐帧时码解码失败：'+errors.decode('utf8','replace')[-250:])
    data=json.loads(output)
    stream=data['streams'][0]
    frames=data['frames']
    if not frames or any('pts' not in f for f in frames):
        raise ValueError('原片缺少可复核的逐帧时间基')
    ticks=[int(f['pts']) for f in frames]
    duration=int(frames[-1].get('duration') or frames[-1].get('pkt_duration') or 0)
    if duration<=0 and 'duration_ts' in stream and 'start_pts' in stream:
        duration=int(stream['start_pts'])+int(stream['duration_ts'])-ticks[-1]
    return Fraction(stream['time_base']),ticks,duration


def _decode_timeline(source, cancel):
    try:
        import av
    except ImportError:
        return _ffprobe_timeline(source,cancel)
    with av.open(str(source)) as container:
        stream=container.streams.video[0]
        scale=Fraction(stream.time_base)
        ticks=[]
        last_duration=0
        for frame in container.decode(stream):
            cancel()
            if frame.pts is None or Fraction(frame.time_base)!=scale:
                raise ValueError('原片缺少可复核的逐帧时间基')
            ticks.append(int(frame.pts))
            last_duration=int(frame.duration or 0)
        if last_duration<=0 and stream.start_time is not None and stream.duration is not None and ticks:
            last_duration=int(stream.start_time+stream.duration-ticks[-1])
    return scale,ticks,last_duration


def read_clock(source, expected, cancel):
    scale,ticks,last_duration=_decode_timeline(source,cancel)
    if len(ticks)!=len(expected) or len(ticks)<2 or last_duration<=0 or min(np.diff(ticks))<=0:
        raise ValueError('原片逐帧曝光或末帧时长无法核对')
    origin=ticks[0]
    relative=[v-origin for v in ticks]
    seconds=np.asarray(relative)*float(scale)
    # The independent FFmpeg showinfo path formats pts_time as decimal text.
    if not np.allclose(seconds,expected,rtol=1e-6,atol=1e-5):
        raise ValueError('两次原片解码得到的帧时码不一致')
    end_tick=relative[-1]+last_duration
    return dict(schema='octap-exposure-clock-1',time_base=[scale.numerator,scale.denominator],
        pts_origin=origin,pts_ticks=relative,end_tick=end_tick,
        source_mode='one actual decoded exposure per index',
        analysis_mode='one uniformly spaced editing frame per original exposure',
        playback_mode='hold each exposure until its next original presentation timestamp')


def conform(raw, source, cancel, expected=None):
    clock=read_clock(source,raw['timestamps_s'] if expected is None else expected,cancel)
    tick=Fraction(*clock['time_base']);p=clock['pts_ticks'];end=clock['end_tick']
    duration=float(tick*end)
    rate=len(p)/duration
    # The physics/pose stack expects regular samples. Keep a separate exact
    # source clock so this internal analysis time is never used for seeking.
    shots=[]
    for shot in raw['shots']:
        a,b=shot['first'],shot['end']
        shots.append(dict(shot,start_seconds=a/rate,end_seconds=b/rate,
            source_start_seconds=float(p[a]*tick),source_end_seconds=float((p[b] if b<len(p) else end)*tick)))
    return dict(raw,exposure_clock=clock,fps=rate,duration=duration,shots=shots,
                timestamps_s=[i/rate for i in range(len(p))],
                source_pts_s=[float((clock['pts_origin']+v)*tick) for v in p])


def source_time(clock,index):
    p=clock['pts_ticks'];end=clock['end_tick']
    if not 0<=index<len(p):raise IndexError('原片曝光索引超出范围')
    tick=Fraction(*clock['time_base'])
    return float(tick*(p[index]+clock['pts_origin'])),float(tick*((p[index+1] if index+1<len(p) else end)-p[index]))


def source_at(clock,seconds):
    tick=Fraction(*clock['time_base'])
    return min(len(clock['pts_ticks'])-1,max(0,bisect_right(clock['pts_ticks'],Fraction(seconds)/tick)-1))


def playback_rate(clock):
    p=clock['pts_ticks']+[clock['end_tick']]
    step=min(b-a for a,b in zip(p,p[1:]))
    needed=math.ceil(1/(Fraction(*clock['time_base'])*step))
    for rate in (24,25,30,48,50,60,100,120,240):
        if rate>=needed:return rate
    return needed


"""Camera-only companion process; no robot imports or command interfaces."""
import argparse,json,os,time
from pathlib import Path
import cv2,h5py,numpy as np


def main(a):
    cv2.setNumThreads(1)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{1})
    status=dict(captured=0,error=None,exposure_timestamps_available=False)
    cap=cv2.VideoCapture(a.device,cv2.CAP_V4L2)
    start=time.monotonic()
    try:
        if not cap.isOpened():raise RuntimeError('Camera unavailable')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        with h5py.File(a.out/'camera.h5','x') as f:
            g=f.create_group('camera')
            datasets={}
            for name,shape,dtype in [('pixels',(224,224,3),'u1'),
                ('read_begin_monotonic_ns',(),'<i8'),('read_end_monotonic_ns',(),'<i8'),('realtime_ns',(),'<i8')]:
                datasets[name]=g.create_dataset(name,shape=(0,)+shape,maxshape=(None,)+shape,
                    dtype=dtype,chunks=(1,)+shape,compression='lzf')
            while time.monotonic()-start<a.seconds+5 and not (a.out/'stop-camera').exists():
                begin=time.monotonic_ns();ok,bgr=cap.read();end=time.monotonic_ns()
                if not ok:raise RuntimeError('Camera read failed')
                rgb=cv2.cvtColor(cv2.resize(bgr,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                n=status['captured']
                for name,value in dict(pixels=rgb,read_begin_monotonic_ns=begin,
                    read_end_monotonic_ns=end,realtime_ns=time.time_ns()).items():
                    datasets[name].resize(n+1,axis=0);datasets[name][n]=value
                status['captured']+=1
                if n%5==0:
                    f.flush()
                    temporary=a.out/'camera-state.tmp'
                    temporary.write_text(json.dumps(dict(monotonic_ns=end,captured=status['captured'],
                        duration_s=time.monotonic()-start)))
                    temporary.replace(a.out/'camera-state.json')
                    if status['captured']>=15:(a.out/'camera-ready').touch()
    except Exception as exc:status['error']=repr(exc)
    finally:
        cap.release();status['duration_s']=time.monotonic()-start
        (a.out/'camera-result.json').write_text(json.dumps(status,indent=2)+'\n')
    if status['error']:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='/dev/video60');p.add_argument('--seconds',type=float,required=True)
    main(p.parse_args())

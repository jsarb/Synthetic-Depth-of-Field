"""Capture checkerboard views over USB and solve StereoPi metric calibration."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from stereopi import DEFAULT_URL, StereoPiStream, split_stereo
from stereo import ROOT

WINDOW = 'StereoPi calibration | Space capture | Enter solve | Q quit'


def calibrate(object_points, left, right, size):
    rms_left, kl, dl, _, _ = cv2.calibrateCamera(object_points, left, size, None, None)
    rms_right, kr, dr, _, _ = cv2.calibrateCamera(object_points, right, size, None, None)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, kl, dl, kr, dr, rotation, translation, *_ = cv2.stereoCalibrate(
        object_points, left, right, kl, dl, kr, dr, size, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=criteria)
    return {'K_left':kl,'D_left':dl,'K_right':kr,'D_right':dr,'R':rotation,'T_m':translation,
            'image_size':np.int32(size),'rms_left_px':rms_left,'rms_right_px':rms_right,
            'rms_stereo_px':rms_stereo,'baseline_m':np.linalg.norm(translation)}


def corners(image, board):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    small = gray
    if gray.shape[1] > 1600:
        scale = 1600 / gray.shape[1]
        small = cv2.resize(gray,(1600,round(gray.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    found, points = cv2.findChessboardCornersSB(small,board,cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    points = points.reshape(-1,1,2)
    if small is not gray:
        points *= np.float32([gray.shape[1]/small.shape[1],gray.shape[0]/small.shape[0]])
        cv2.cornerSubPix(gray,points,(5,5),(-1,-1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,30,.01))
    return points


def capture(args):
    if min(args.columns,args.rows)<3 or not np.isfinite(args.square_mm) or args.square_mm<=0:
        raise ValueError('Specify at least 3 by 3 inner corners and a positive square size in mm')
    if args.columns==args.rows:
        raise ValueError('Use a nonsquare inner-corner grid to reduce matching-order ambiguity')
    out = args.output
    board = (args.columns,args.rows)
    world = np.zeros((board[0]*board[1],3),np.float32)
    world[:,:2] = np.mgrid[0:board[0],0:board[1]].T.reshape(-1,2)*(args.square_mm/1000)
    left_pts, right_pts = [], []
    sequence = 0
    latest = None
    message = 'Show the full checkerboard to both cameras and press Space.'
    start = monotonic()
    with StereoPiStream(args.url) as stream:
        cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
        try:
            while True:
                frame = stream.read(after=sequence,timeout=.025)
                if frame is not None:
                    sequence = frame.sequence
                    latest = split_stereo(frame.bgr,rotate=not args.upright,swap=not args.as_sent_order)
                    canvas = cv2.resize(np.hstack(latest),None,fx=.67,fy=.67,
                                        interpolation=cv2.INTER_AREA)
                    cv2.rectangle(canvas,(0,0),(canvas.shape[1],37),(30,30,30),-1)
                    cv2.putText(canvas, f'{len(left_pts)} pairs | {message}', (10,24),
                                cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(WINDOW,canvas)
                if latest is None and monotonic()-start>12:
                    raise RuntimeError('No live StereoPi frames received')
                key = cv2.waitKey(5)&255
                if key in (ord('q'),27) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                    return
                if key == 32 and latest is not None:
                    lp,rp = (corners(eye,board) for eye in latest)
                    if lp is None or rp is None:
                        message = 'Board not found in both views. Reposition it and try again.'
                        continue
                    # Common SBS geometry keeps both views roughly upright and grid axes aligned.
                    if np.dot(lp[-1,0]-lp[0,0],rp[-1,0]-rp[0,0])<0:
                        rp = np.ascontiguousarray(rp[::-1])
                    if any(np.sqrt(np.mean((lp-old)**2))<12 for old in left_pts):
                        message = 'Move or tilt the checkerboard before taking another sample.'
                        continue
                    left_pts.append(lp)
                    right_pts.append(rp)
                    sample_dir = out.parent/'checkerboard_pairs'
                    sample_dir.mkdir(parents=True,exist_ok=True)
                    for name,image in zip(('left','right'),latest):
                        cv2.imwrite(str(sample_dir/f'{out.stem}_{len(left_pts):02d}_{name}.png'),image)
                    message = 'Captured. Change angle, distance or position.'
                if key in (10,13) and latest is not None:
                    if len(left_pts)<12:
                        message = 'Collect at least 12 different views before solving.'
                        continue
                    size = latest[0].shape[:2][::-1]
                    solved = calibrate([world]*len(left_pts),left_pts,right_pts,size)
                    if not all(np.isfinite(solved[k]).all() for k in ('K_left','K_right','R','T_m','rms_stereo_px')):
                        raise RuntimeError('Calibration did not converge to finite parameters')
                    if solved['rms_stereo_px']>1.5 or solved['T_m'][0,0]>=0:
                        message = 'High reprojection error or camera order issue. Add varied views.'
                        print(f"Rejected calibration: RMS {solved['rms_stereo_px']:.3f} px, T {solved['T_m'].ravel()}",flush=True)
                        continue
                    out.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(out,**solved,board_inner_corners=board,square_mm=args.square_mm,
                                        rotate180=not args.upright,swap=not args.as_sent_order)
                    print(f"Saved {out}. Stereo reprojection RMS {solved['rms_stereo_px']:.3f} px. "
                          f"Baseline {1000*solved['baseline_m']:.1f} mm.")
                    return
        finally:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--columns',type=int,required=True)
    parser.add_argument('--rows',type=int,required=True)
    parser.add_argument('--square-mm',type=float,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'output/calibration.npz')
    parser.add_argument('--url',default=DEFAULT_URL)
    parser.add_argument('--upright',action='store_true')
    parser.add_argument('--as-sent-order',action='store_true')
    args = parser.parse_args()
    if args.output.suffix.lower()!='.npz':
        parser.error('Use a .npz output path')
    capture(args)


if __name__ == '__main__':
    main()


"""Rectify camera pairs, match disparity, and prepare a separate depth map for rendering."""

from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent


def read_middlebury(path):
    """Read the values needed from a rectified Middlebury calib.txt."""
    text = path.read_text(encoding='utf-8')
    intrinsic = re.search(r'^cam0=\[([^\]]+)\]', text, re.MULTILINE)
    baseline = re.search(r'^baseline=([^\r\n]+)', text, re.MULTILINE)
    if intrinsic is None or baseline is None:
        raise ValueError('Expected cam0 and baseline in the Middlebury calibration')

    def number(key, default):
        field = re.search(r'^' + key + r'=([^\r\n]+)', text, re.MULTILINE)
        return float(field.group(1)) if field else default

    return {'fx_px': float(intrinsic.group(1).split()[0]),
            'baseline_m': float(baseline.group(1)) / 1000,
            'doffs_px': number('doffs', 0), 'ndisp': int(number('ndisp', 96))}


class Rectifier:
    """Build camera remaps once and rescale the intrinsics to the processing size."""

    def __init__(self, calibration, native_size, width, rectified_cal=None):
        native_w, native_h = native_size
        width = min(width, native_w)
        self.size = (width, round(native_h * width / native_w))
        self.native_size = native_size
        self.maps = None
        self.cal = None if rectified_cal is None else rectified_cal.copy()
        self.ndisp = 96 if self.cal is None else self.cal.get('ndisp', 96)

        if calibration is not None:
            with np.load(calibration, allow_pickle=False) as data:
                if tuple(data['image_size']) != native_size:
                    raise ValueError(f'Calibration is for {tuple(data["image_size"])} per eye; '
                                     f'the input is {native_size}. Use a matching calibration.')
                model = str(data.get('lens_model', 'pinhole'))
                inputs = (data['K_left'], data['D_left'], data['K_right'], data['D_right'],
                          native_size, data['R'], data['T_m'])
                if model == 'pinhole':
                    r1, r2, p1, p2 = cv2.stereoRectify(
                        *inputs, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:4]
                    make_map = cv2.initUndistortRectifyMap
                elif model == 'fisheye':
                    flag = getattr(cv2.fisheye, 'CALIB_ZERO_DISPARITY', 1 << 10)
                    r1, r2, p1, p2 = cv2.fisheye.stereoRectify(*inputs, flags=flag, balance=0)[:4]
                    if not np.isfinite(p1[0, 0]) or p1[0, 0] < .1 * data['K_left'][0, 0]:
                        raise ValueError('Fisheye calibration gives an unusable field of view')
                    make_map = cv2.fisheye.initUndistortRectifyMap
                else:
                    raise ValueError(f'Unsupported lens model: {model}')
                tx, ty = p2[:2, 3]
                if tx >= 0 or abs(ty) > abs(tx):
                    raise ValueError('Stereo calibration requires a horizontal baseline and left/right camera order')
                self.maps = [make_map(data[f'K_{eye}'], data[f'D_{eye}'], rot, proj,
                                      native_size, cv2.CV_16SC2)
                             for eye, rot, proj in [('left', r1, p1), ('right', r2, p2)]]
                self.cal = {'fx_px': float(p1[0, 0]), 'baseline_m': float(-tx / p2[0, 0]),
                            'doffs_px': float(p2[0, 2] - p1[0, 2])}

        ratio = width / native_w
        if self.cal is not None:
            self.cal['fx_px'] *= ratio
            self.cal['doffs_px'] *= ratio
            if not all(np.isfinite(list(self.cal.values()))) or min(self.cal['fx_px'], self.cal['baseline_m']) <= 0:
                raise ValueError('Calibration requires a positive focal length and baseline')
            if rectified_cal is not None:
                self.ndisp = max(16, int(np.ceil(self.ndisp * ratio)))
        white = np.full((native_h, native_w), 255, np.uint8)
        self.valid = [self.warp(white, i) > 250 for i in range(2)]

    def warp(self, image, eye):
        if self.maps is not None:
            image = cv2.remap(image, *self.maps[eye], interpolation=cv2.INTER_LINEAR)
        return cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)

    def prepare(self, left, right):
        if left.shape[:2][::-1] != self.native_size or right.shape != left.shape:
            raise ValueError('The two views must have the same size and agree with the initial frame')
        return self.warp(left, 0), self.warp(right, 1)

    def disparity(self, left, right, ndisp):
        gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
        if any(cv2.meanStdDev(image)[1][0, 0] < 1.5 for image in gray):
            return np.full(left.shape[:2], np.nan, np.float32)
        disparity = compute_disparity(*gray, max_disp=ndisp, lr_threshold=1.5)
        y, x = np.indices(disparity.shape)
        xr = np.rint(x - np.nan_to_num(disparity, nan=0)).astype(int)
        w = disparity.shape[1]
        valid = self.valid[0] & (xr >= 0) & (xr < w) & self.valid[1][y, np.clip(xr, 0, w-1)]
        disparity[~valid] = np.nan
        return disparity



def compute_disparity(left_rgb: np.ndarray, right_rgb: np.ndarray, max_disp:int=128, block_size:int=5,
                      lr_threshold:float|None=None, pad_search:bool=True, *,
                      uniqueness_ratio:int=7, speckle_window:int=80, speckle_range:int=2) -> np.ndarray:
    if left_rgb.shape !=right_rgb.shape: raise ValueError('Images must match size')
    if block_size < 3 or block_size % 2 != 1: raise ValueError('Block size must be odd and >= 3')
    if not np.isfinite(max_disp) or max_disp <= 0: raise ValueError('max_disp must be positive')
    if min(uniqueness_ratio, speckle_window, speckle_range) < 0:
        raise ValueError('Uniqueness and speckle parameters must be nonnegative')
    l=cv2.cvtColor(left_rgb,cv2.COLOR_RGB2GRAY) if left_rgb.ndim==3 else left_rgb
    r=cv2.cvtColor(right_rgb,cv2.COLOR_RGB2GRAY) if right_rgb.ndim==3 else right_rgb
    max_disp=max(16,int(np.ceil(max_disp/16))*16)
    max_disp=min(max_disp, (left_rgb.shape[1]//16-1)*16)
    if max_disp <16:raise ValueError('Images too narrow for SGBM')
    sg=cv2.StereoSGBM_create(minDisparity=0,numDisparities=max_disp,blockSize=block_size,
                            P1=8*block_size**2,P2=32*block_size**2,
                            disp12MaxDiff=1,uniquenessRatio=uniqueness_ratio,
                            speckleWindowSize=speckle_window,speckleRange=speckle_range,
                            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    def match(a,b):
        # SGBM otherwise discards the whole ndisp-wide left strip, even when
        # smaller disparities there have valid correspondences in both views.
        if pad_search:
            a=cv2.copyMakeBorder(a,0,0,max_disp,0,cv2.BORDER_REPLICATE)
            b=cv2.copyMakeBorder(b,0,0,max_disp,0,cv2.BORDER_REPLICATE)
        result=sg.compute(a,b).astype(np.float32)/16.0
        if pad_search: result=result[:,max_disp:]
        xx=np.arange(result.shape[1])[None,:]
        # Reject matches into artificial padding or outside the original view.
        result[(result<0)|(xx-result<0)]=np.nan
        return result
    d=match(l,r)  # disparity zero is valid when doffs > 0
    if lr_threshold is not None:
        if lr_threshold < 0: raise ValueError('LR threshold must be nonnegative')
        # Flipped right/left pair permits the same positive-disparity matcher.
        dr=match(np.ascontiguousarray(r[:,::-1]),np.ascontiguousarray(l[:,::-1]))[:,::-1].copy()
        yy,xx=np.indices(d.shape)
        xr=np.rint(xx-np.nan_to_num(d,nan=0)).astype(int)
        inside=(xr>=0)&(xr<d.shape[1])
        sampled=dr[yy,np.clip(xr,0,d.shape[1]-1)]
        consistent=inside&np.isfinite(sampled)&(np.abs(d-sampled)<=lr_threshold)
        d[~consistent]=np.nan
    return d


def disparity_to_depth(d:np.ndarray, cal:dict)->np.ndarray:
    # Middlebury calibration: Z [m] = fx [px]* baseline [mm] /(disp [px]+doffs [px]) /1000
    denom=d + cal['doffs_px']
    out=np.full(d.shape,np.nan,np.float32)
    good=np.isfinite(denom)&(denom>0)
    out[good]=(cal['fx_px']*cal['baseline_m']/denom[good]).astype(np.float32)
    return out


def _surface_disparity(disparity, measured, x, y, width, height, base_tolerance):
    """Fit a disparity plane when matches support one surface across a region."""
    if measured.sum() < max(32, .14 * measured.size):
        return None

    coordinates = np.column_stack((x / width, y / height, np.ones(x.size)))
    samples, design = disparity[measured], coordinates[measured]
    step = max(1, (len(samples) + 4095) // 4096)
    samples, design = samples[::step], design[::step]
    center = np.median(samples)
    deviations = np.abs(samples - center)
    tolerance = max(base_tolerance, .032 * center)
    preliminary = deviations <= np.clip(3.5 * np.median(deviations), 2 * tolerance, 6 * tolerance)
    if preliminary.sum() < 16:
        return None
    model = np.linalg.lstsq(design[preliminary], samples[preliminary], rcond=None)[0]
    inliers = np.abs(design @ model - samples) <= tolerance
    # Local evidence from a small corner of the region cannot determine its tilt.
    if inliers.mean() < .60 or np.any(np.ptp(design[inliers, :2], axis=0) < .30):
        return None
    model = np.linalg.lstsq(design[inliers], samples[inliers], rcond=None)[0]
    limits = samples[inliers]
    return np.clip(coordinates @ model, limits.min(), limits.max())


def stereo_render_disparity(bgr, disparity, valid):
    """Fit supported color regions, then fill remaining holes from nearby depths."""
    smoothed = cv2.GaussianBlur(bgr, (3, 3), .7)
    lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
    bins = (lab.astype(np.int16) + np.int16([0, 16, 16])) // np.int16([22, 32, 32])
    colors = 100 * bins[..., 0] + 10 * bins[..., 1] + bins[..., 2]
    rendered = np.where(valid, disparity, np.nan)
    fitted = np.zeros(valid.shape, bool)
    min_area = max(256, int(.008 * valid.size))
    base_tolerance = 1.25 * valid.shape[1] / 320
    codes, counts = np.unique(colors, return_counts=True)
    for color in codes[counts >= min_area]:
        _, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(colors == color))
        for label in 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area):
            x0, y0, width, height, _ = stats[label]
            y, x = np.nonzero(components[y0:y0+height, x0:x0+width] == label)
            pixels = y+y0, x+x0
            surface = _surface_disparity(disparity[pixels], valid[pixels], x, y, width, height,
                                         base_tolerance)
            if surface is not None:
                rendered[pixels] = surface
                fitted[pixels] = True

    available = np.isfinite(rendered)
    if available.any() and not available.all():
        y, x = np.indices(valid.shape, dtype=np.float32)
        # Favor like-colored surfaces when a hole borders an occluding object.
        color_weight = np.float32([2.5, 2, 2]) * (valid.shape[1] / 320)
        features = np.dstack((x, y, lab * color_weight))
        seeds = available & (x % 3 == 0) & (y % 3 == 0)
        if seeds.sum() < 16:
            seeds = available
        tree = cKDTree(features[seeds], leafsize=20)
        _, nearest = tree.query(features[~available], eps=.4)
        rendered[~available] = rendered[seeds][nearest]
    return rendered, fitted

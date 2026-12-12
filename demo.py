"""Run live stereo refocusing, compare Depth Anything, or try a saved pair."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from refocus import LayeredDiskRenderer
from stereo import ROOT, Rectifier, disparity_to_depth, read_middlebury, stereo_render_disparity
from stereopi import DEFAULT_URL, StereoPiStream, split_stereo

WINDOW = 'Stereo refocus'
MODEL = 'depth-anything/Depth-Anything-V2-Small-hf'
REVISION = '5426e4f0f36572d16453bbda7a8389317b1bef99'


class MonocularDepth:
    def __init__(self, directory):
        # These imports and the checkpoint download are only needed for --compare.
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        torch.set_num_threads(min(6, os.cpu_count() or 1))
        source = str(directory) if directory else MODEL
        options = {'local_files_only': True} if directory else {
            'revision': REVISION, 'cache_dir': str(ROOT / '.cache')}
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **options)
        self.model = AutoModelForDepthEstimation.from_pretrained(source, **options).eval()

    def predict(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = self.processor(images=rgb, size={'width': 224, 'height': 224}, return_tensors='pt')
        with self.torch.inference_mode():
            prediction = self.model(**batch).predicted_depth
            return self.torch.nn.functional.interpolate(
                prediction[:, None], image.shape[:2], mode='bicubic', align_corners=False
            )[0, 0].numpy()


def sample_pair():
    """Make two rectified textured planes with known shifts of 18 and 7 px."""
    h, w = 256, 352
    rng = np.random.default_rng(221)
    texture = cv2.GaussianBlur(rng.integers(25, 230, (h, w, 3), dtype=np.uint8), (3, 3), .6)
    y, x = np.indices((h, w))
    gray = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
    far = np.stack((gray, np.clip(gray * .72 + 52, 0, 255), gray * .58), axis=2).astype(np.uint8)
    near = np.stack((gray * .47, gray * .69, np.clip(gray + 55., 0, 255)), axis=2).astype(np.uint8)
    foreground = (x >= 130) & (x < 234) & (y >= 64) & (y < 204)
    near[foreground & ((x % 17 == 0) | (y % 17 == 0))] = (25, 85, 230)
    border = foreground & ((x <= 132) | (x >= 231) | (y <= 66) | (y >= 201))
    near[border] = (210, 225, 245)

    def shift(image, n):
        mat = np.float32([[1, 0, -n], [0, 1, 0]])
        return cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    left = np.where(foreground[:, :, None], near, far)
    right = np.where(shift(foreground.astype(np.uint8), 18)[:, :, None], shift(near, 18), shift(far, 7))
    return (left, right), {'fx_px': 235., 'baseline_m': .068, 'doffs_px': 0., 'ndisp': 48}


def virtual_depth(values, limits):
    """A fixed, virtual range for relative inverse depth. These are not measured distances."""
    out = np.full(values.shape, np.nan, np.float32)
    if limits is None:
        return out
    valid = np.isfinite(values)
    lo, hi = limits
    scaled = np.clip((values[valid] - lo) / (hi - lo), 0, 1)
    out[valid] = 1 / (1/1.50 + scaled * (1/.35 - 1/1.50))
    return out


def display_limits(score):
    valid = score[np.isfinite(score)]
    if valid.size < 12:
        return None
    lo, hi = np.quantile(valid, [.05, .95])
    return (float(lo), float(hi)) if hi - lo > 1e-6 else None


def focus_at(depth, point):
    x, y = point
    top, left = max(0, y-12), max(0, x-12)
    patch = depth[top:y+13, left:x+13]
    yy, xx = np.indices(patch.shape)
    distance = (yy+top-y)**2 + (xx+left-x)**2
    valid = np.isfinite(patch) & (distance <= 144)
    center = patch[valid & (distance <= 9)]
    if center.size >= 3:
        return float(np.median(center))
    if valid.any():
        return float(patch.flat[np.argmin(np.where(valid, distance, np.inf))])
    return None


def heat(depth, limits):
    valid = np.isfinite(depth) & (depth > 0)
    pixels = np.full(depth.shape, .5, np.float32)
    if limits:
        lo, hi = limits
        pixels[valid] = np.clip((1 / depth[valid] - lo) / (hi - lo), 0, 1)
    image = cv2.applyColorMap((pixels * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = (75, 75, 75)
    return image



def estimate(left, right, geometry, args, mono, scales):
    disparity = geometry.disparity(left, right, args.ndisp or geometry.ndisp)
    matched = np.isfinite(disparity)
    depth = disparity_to_depth(disparity, geometry.cal) if geometry.cal else None
    if depth is not None:
        matched &= np.isfinite(depth)
        disparity[~matched] = np.nan
    filled, fitted = stereo_render_disparity(left, disparity, matched) if matched.any() else (
        disparity, np.zeros_like(matched))
    if geometry.cal:
        filled_depth = disparity_to_depth(filled, geometry.cal)
    else:
        if scales['disparity'] is None:
            scales['disparity'] = display_limits(disparity)
        depth = virtual_depth(disparity, scales['disparity'])
        filled_depth = virtual_depth(filled, scales['disparity'])
    views = [{'name': 'stereo', 'depth': depth, 'filled': filled_depth, 'metric': bool(geometry.cal),
              'fitted': fitted, 'score': disparity, 'coverage': matched.sum() / max(1, geometry.valid[0].sum())}]

    if mono is not None:
        relative = mono.predict(left)
        relative[~geometry.valid[0]] = np.nan
        if scales['monocular'] is None:
            scales['monocular'] = display_limits(relative)
        virtual = virtual_depth(relative, scales['monocular'])
        views.append({'name': 'monocular', 'depth': virtual, 'filled': virtual, 'metric': False,
                      'score': relative, 'coverage': np.isfinite(relative).sum() / max(1, geometry.valid[0].sum())})

    rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    for view in views:
        filled = view['filled']
        valid = np.isfinite(filled) & (filled > 0)
        view['renderer'] = LayeredDiskRenderer(rgb, filled, layers=args.layers) if valid.any() else None
    return views


def render(left, view, focus, fnumber, focal):
    raw, filled = view['depth'], view['filled']
    x, y = focus
    if view['name'] == 'monocular':
        source = 'relative'
    elif view['fitted'][y, x]:
        source = 'surface fit'
    elif np.isfinite(raw[y, x]):
        source = 'matched'
    else:
        source = 'filled'
    z = focus_at(raw if source == 'matched' else filled, focus)
    renderer = view['renderer']
    if z is None or renderer is None:
        return left, None, 'none'
    minimum = focal / 1000 * 1.01
    if renderer.depth.min() < minimum:
        # Optical preview only. Saved depth and focus keep their original numbers.
        renderer = LayeredDiskRenderer(renderer.rgb, np.maximum(renderer.depth, minimum),
                                       layers=renderer.n_layers)
    focused = renderer.render(max(z, minimum), fnumber, focal, left.shape[1] * focal / 36, max_coc_px=32)
    return cv2.cvtColor(focused, cv2.COLOR_RGB2BGR), z, source


def visual_maps(view):
    filled = view['filled']
    inverse = np.divide(1, filled, out=np.full(filled.shape, np.nan, np.float32),
                        where=np.isfinite(filled) & (filled > 0))
    limits = display_limits(inverse)
    return heat(view['depth'], limits), heat(filled, limits)


def preview(left, views, results, focus, show_filled, preview_size):
    w, h = preview_size
    x, y = focus
    marker = (round((x+.5) * w / left.shape[1]-.5), round((y+.5) * h / left.shape[0]-.5))
    rows = []
    for view, (image, distance, source) in zip(views, results):
        measured, filled = visual_maps(view)
        label = 'Stereo' if view['name'] == 'stereo' else 'Depth Anything V2 Small'
        unit = 'm' if view['metric'] else 'virtual m'
        z = f'{distance:.2f} {unit}, {source}' if distance is not None else 'no depth at focus'
        labels = (label, f'{view["coverage"]:.0%} estimated | ' + ('render depth' if show_filled else 'raw depth'), z)
        panels = (left, filled if show_filled else measured, image)
        row = np.full((h+25, w*3, 3), 34, np.uint8)
        for i, (panel, name) in enumerate(zip(panels, labels)):
            small = cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA)
            cv2.drawMarker(small, marker, (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            row[25:, i*w:(i+1)*w] = small
            cv2.putText(row, name, (i*w+6, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv2.LINE_AA)
        rows.append(row)
    return np.vstack(rows)


def save_result(args, left, right, views, results, point, fnumber, focal, geometry):
    folder = args.output / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)

    def write(name, image):
        if not cv2.imwrite(str(folder/name), image):
            raise OSError(f'Could not write {folder/name}')

    write('left.png', left)
    write('right.png', right)
    settings = {'focus_pixel_xy': list(point), 'f_number': fnumber, 'focal_length_mm': focal,
                'sensor_width_mm': 36, 'layers': args.layers, 'calibration': geometry.cal, 'methods': {}}
    for view, (photo, distance, source) in zip(views, results):
        name = view['name']
        suffix = 'm' if view['metric'] else 'virtual_m'
        np.save(folder/f'{name}_depth_{suffix}.npy', view['depth'])
        np.save(folder/f'{name}_render_depth_{suffix}.npy', view['filled'])
        np.save(folder/('stereo_disparity_px.npy' if name == 'stereo' else 'monocular_relative.npy'), view['score'])
        write(f'{name}_depth.png', visual_maps(view)[0])
        write(f'{name}_refocus.png', photo)
        settings['methods'][name] = {'focus_depth': distance, 'focus_source': source,
                                     'metric': view['metric'], 'coverage': float(view['coverage'])}
    (folder/'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {folder}', flush=True)
    return folder



def first_frame(stream):
    frame = stream.read(timeout=12)
    if frame is None:
        status, _, _ = stream.status()
        raise RuntimeError(f'No StereoPi video at {stream.url}. Check the USB preview. {status}')
    return frame


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'Could not read {path}')
    return image


def run(args):
    live = not (args.sample or args.pair or args.frame)
    calibration = args.calibration
    if live and calibration is None and not args.relative:
        calibration = ROOT / 'calibration.npz'
    rectified_cal = None
    rotation, swap = True, True
    if calibration and calibration.suffix.lower() == '.txt':
        rectified_cal, calibration = read_middlebury(calibration), None
    if calibration is not None:
        with np.load(calibration, allow_pickle=False) as data:
            rotation = bool(data.get('rotate180', True))
            swap = bool(data.get('swap', True))
    orientation = {'rotate': rotation and not args.upright, 'swap': swap and not args.as_sent_order}

    with (StereoPiStream(args.url) if live else nullcontext()) as stream:
        sequence = 0
        if stream:
            frame = first_frame(stream)
            sequence = frame.sequence
            pair = split_stereo(frame.bgr, **orientation)
        elif args.sample:
            pair, rectified_cal = sample_pair()
        elif args.pair:
            pair = tuple(read_image(path) for path in args.pair)
        else:
            pair = split_stereo(read_image(args.frame), **orientation)

        if pair[0].shape != pair[1].shape:
            raise ValueError('The left and right images must have the same dimensions')
        geometry = Rectifier(calibration, pair[0].shape[:2][::-1], args.width, rectified_cal)
        w, h = geometry.size
        if min(w, h) < 32:
            raise ValueError('Use images and a processing width of at least 32 pixels per dimension')
        point = tuple(args.focus or (w//2, h//2))
        if not (0 <= point[0] < w and 0 <= point[1] < h):
            raise ValueError(f'Focus pixel must lie inside the {w} x {h} processed image')
        mono = MonocularDepth(args.model_dir) if args.compare else None
        scales = dict(disparity=None, monocular=None)
        left, right = geometry.prepare(*pair)
        views = estimate(left, right, geometry, args, mono, scales)
        if args.headless:
            results = [render(left, view, point, args.aperture, args.focal) for view in views]
            save_result(args, left, right, views, results, point, args.aperture, args.focal, geometry)
            return

        gui(args, stream, sequence, left, right, views, point, mono, scales, geometry, orientation)


def gui(args, stream, sequence, left, right, views, point, mono, scales, geometry, orientation):
    w, h = geometry.size
    scale = min(1., 290/w, (266 if mono else 520)/h)
    preview_size = pw, ph = round(w*scale), round(h*scale)
    show_filled = False
    redraw = True
    displayed = None

    def refresh(_=None):
        nonlocal redraw
        redraw = True

    def click(event, x, y, flags, parameter):
        nonlocal point
        y = y % (ph+25) - 25
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < pw*3 and 0 <= y < ph:
            point = (min(w-1, int(((x % pw)+.5) * w / pw)), min(h-1, int((y+.5)*h/ph)))
            refresh()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.createTrackbar('Aperture x10', WINDOW, round(args.aperture*10), 160, refresh)
        cv2.createTrackbar('Focal length mm', WINDOW, round(args.focal), 100, refresh)
        cv2.setMouseCallback(WINDOW, click)
        print('Click an object to focus. D switches depth views, S saves, Q quits.', flush=True)
        while True:
            frame = stream.read(after=sequence, timeout=.002) if stream else None
            if frame is not None:
                sequence = frame.sequence
                left, right = geometry.prepare(*split_stereo(frame.bgr, **orientation))
                views = estimate(left, right, geometry, args, mono, scales)
                refresh()
            if redraw:
                aperture = max(.7, cv2.getTrackbarPos('Aperture x10', WINDOW) / 10)
                focal = max(10, cv2.getTrackbarPos('Focal length mm', WINDOW))
                results = [render(left, view, point, aperture, focal) for view in views]
                displayed = (left, right, views, results, point, aperture, focal)
                cv2.imshow(WINDOW, preview(left, views, results, point, show_filled, preview_size))
                redraw = False
            key = cv2.waitKey(12) & 255
            if key in (ord('q'), ord('Q'), 27):
                break
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break
            if key in (ord('d'), ord('D')):
                show_filled = not show_filled
                refresh()
            if key in (ord('s'), ord('S')):
                save_result(args, *displayed, geometry)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sample', action='store_true', help='use a generated rectified pair')
    source.add_argument('--pair', type=Path, nargs=2, metavar=('LEFT', 'RIGHT'))
    source.add_argument('--frame', type=Path, help='saved packed StereoPi frame, in stream order')
    parser.add_argument('--url', default=DEFAULT_URL, help='StereoPi H.264 preview WebSocket')
    cal = parser.add_mutually_exclusive_group()
    cal.add_argument('--calibration', type=Path, help='rig calibration .npz or rectified Middlebury calib.txt')
    cal.add_argument('--relative', action='store_true', help='skip the bundled live calibration; assume rectified views')
    parser.add_argument('--compare', action='store_true', help='add Depth Anything V2 Small')
    parser.add_argument('--model-dir', type=Path, help='use a local Depth Anything V2 Small checkpoint')
    parser.add_argument('--width', type=int, default=320, help='per-eye processing width (default: 320)')
    parser.add_argument('--ndisp', type=int, help='disparity search range in processing pixels')
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--aperture', type=float, default=2.)
    parser.add_argument('--focal', type=float, default=35., help='virtual focal length in mm')
    parser.add_argument('--focus', type=int, nargs=2, metavar=('X','Y'), help='initial focus pixel at processing size')
    parser.add_argument('--upright', action='store_true', help='skip the stream rotation')
    parser.add_argument('--as-sent-order', action='store_true', help='skip swapping the stream halves')
    parser.add_argument('--headless', action='store_true', help='process and save one pair without opening a window')
    parser.add_argument('--output', type=Path, default=ROOT/'output')
    args = parser.parse_args()
    if args.width < 32 or args.layers < 2 or (args.ndisp is not None and args.ndisp < 1):
        parser.error('Use width >= 32, layers >= 2 and a positive disparity range')
    if not .7 <= args.aperture <= 16 or not 10 <= args.focal <= 100:
        parser.error('Use an aperture between f/0.7 and f/16 and focal length from 10 to 100 mm')
    if args.sample and (args.calibration or args.relative):
        parser.error('The generated sample has its own calibration')
    if args.model_dir and not args.compare:
        parser.error('--model-dir is used with --compare')
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, cv2.error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()


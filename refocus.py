"""Disk-layer defocus in linear light, compositing far to near."""

import cv2
import numpy as np
from scipy import ndimage as ndi


def fill_invalid_depth(depth:np.ndarray)->np.ndarray:
    d=depth.copy().astype(np.float32)
    valid=np.isfinite(d)&(d>0)
    if not np.any(valid): raise ValueError('No valid depth pixels; check stereo pair/calibration')
    if np.all(valid): return d
    # Nearest valid sample gives a conservative fill for SGBM holes.
    indices=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    return np.asarray(d[tuple(indices)],np.float32)


def coc_diameter_px(depth_m:np.ndarray, focus_m:float, fnumber:float,
                    focal_length_mm:float, fx_px:float)->np.ndarray:
    """Thin lens geometrical circle of confusion in output image pixels.

    v(z) = f*z/(z-f); D=f/N; c=D*|v(z)-v(focus)|/v(z)
    convert physical sensor size using pixel pitch f/fx.
    """
    if not np.all(np.isfinite([focus_m,fnumber,focal_length_mm,fx_px])) or focal_length_mm<=0 or fx_px<=0 or focus_m<=focal_length_mm/1000 or fnumber<=0:
        raise ValueError('Finite positive optics required; focus must exceed focal length')
    f=focal_length_mm/1000
    z=np.asarray(depth_m,dtype=np.float64)
    if np.any(~np.isfinite(z)) or np.any(z<=f): raise ValueError('Depth must be finite and exceed focal length')
    # Algebraically identical to the thin-lens equation, stable at large z.
    return fx_px*f/fnumber*np.abs(z-focus_m)/(z*(focus_m-f))


def srgb_to_linear(rgb):
    x = np.asarray(rgb, np.float32) / 255
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    encoded = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    return np.round(np.clip(encoded, 0, 1)*255).astype(np.uint8)


def disk_kernel(radius):
    """Subpixel area sampling (4x4) of an ideal circular aperture footprint."""
    if radius < .25:
        return np.ones((1, 1), np.float32)
    half = int(np.ceil(radius + .5))
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    kernel = np.zeros(xx.shape, np.float32)
    for dy in (-.375, -.125, .125, .375):
        for dx in (-.375, -.125, .125, .375):
            kernel += ((xx+dx)**2+(yy+dy)**2 <= radius**2)
    return kernel/kernel.sum()


class LayeredDiskRenderer:
    """Cache the image/depth decomposition so GUI controls only change PSFs."""
    def __init__(self, rgb, depth, layers=24, *, cache_layers=True):
        if rgb.shape[:2] != depth.shape:
            raise ValueError('Image and depth must have identical dimensions')
        if layers < 2:
            raise ValueError('At least two depth layers are required')
        self.n_layers = layers
        self.rgb = np.asarray(rgb, np.uint8)
        self.image = srgb_to_linear(rgb)
        self.depth = fill_invalid_depth(depth)
        inverse = 1/self.depth
        self.labels = np.minimum(layers-1, ((inverse-inverse.min()) /
                                 max(float(np.ptp(inverse)), 1e-8)*layers).astype(np.int32))
        self.layers = []
        for k in np.unique(self.labels):  # increasing inverse depth = far to near
            mask = self.labels == k
            cached = (mask.astype(np.float32),self.image*mask[...,None]) if cache_layers else None
            self.layers.append((float(np.median(self.depth[mask])),k,cached))
        far_mask = self.labels == self.layers[0][1]
        indices = ndi.distance_transform_edt(~far_mask, return_distances=False, return_indices=True)
        self.background = self.image[tuple(indices)]

    def render(self, focus_m, fnumber, focal_length_mm, fx_px, max_coc_px=50):
        if not np.isfinite(max_coc_px) or max_coc_px <= 0:
            raise ValueError('max_coc_px must be positive and finite')
        diameters = coc_diameter_px(np.array([v[0] for v in self.layers]), focus_m,
                                   fnumber, focal_length_mm, fx_px)
        # Preserve exact identity for a focused, constant-depth scene.
        if np.max(diameters) < 1e-4:
            return self.rgb.copy()
        out = np.zeros_like(self.image)
        coverage = np.zeros(self.depth.shape,np.float32)
        for (_, label, cached), diameter in zip(self.layers, diameters):
            if cached is None:
                alpha = (self.labels == label).astype(np.float32)
                premultiplied = self.image*alpha[...,None]
            else:
                alpha,premultiplied = cached
            kernel = disk_kernel(float(np.clip(diameter, 0, max_coc_px))/2)
            a = np.clip(cv2.filter2D(alpha, -1, kernel, borderType=cv2.BORDER_REPLICATE), 0, 1)
            color = cv2.filter2D(premultiplied, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            out = color+out*(1-a[..., None])
            coverage = a+coverage*(1-a)
        # Adjacent bins on a sloping surface leave partial coverage after blur.
        # Normalize visible contributions instead of exposing far texture at
        # every bin boundary. Extend background only where no layer contributes.
        out = np.where(coverage[...,None]>1e-6,
                       out/np.maximum(coverage[...,None],1e-6),self.background)
        return linear_to_srgb(out)

# Stereo depth and refocusing

Project uses a StereoPi v2 to build a depth map, then blur the image based on a chosen focus point and virtual aperture.

## Setup

Connect the StereoPi v2 to the host computer over USB. In the addresses below, replace `<stereopi-ip>` with the IP address assigned to your StereoPi. Open `http://<stereopi-ip>` in a browser and confirm that the preview displays both cameras.

Install the required packages and perform calibration. Replace the checkerboard values with its number of inner-corner columns, inner-corner rows, and measured square side length in millimeters.

```bash
python -m pip install -r requirements.txt
python calibrate.py --url ws://<stereopi-ip>:8080 --columns <inner-corner-columns> --rows <inner-corner-rows> --square-mm <square-size-mm>
python demo.py --url ws://<stereopi-ip>:8080 --calibration output/calibration.npz
```

Download the weights from [Depth Anything V2 Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) and place them at root.

Run live demo to compare stereo vs monocular depth estimates.

```bash
python demo.py --url ws://<stereopi-ip>:8080 --compare
```




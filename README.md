# Lakeside

A dot-matrix pixel art animation: a swing hanging under a big tree on a lakeside, slowly drifting from summer into autumn, then winter, before looping back to the start.

The whole scene is drawn from code with no external images. Every frame is rendered as a grid of colored round dots with dark gaps between them, so it looks like a warm, nostalgic LED screen.

## Features

- Three-season cycle with smooth color transitions
- Large canopy with hanging strands of leaves in autumn
- A swing that sways like a pendulum
- A lake with light reflections and sparkles that randomly fade in and out
- Falling leaves and snow as particle systems
- Real-time preview and a recording mode for 1080x1920 vertical video, ready for social media

## Installation

```
pip install -r requirements.txt
```

## Usage

Real-time preview (close with `q` or `Esc`):

```
python lakeside.py
```

Record one full cycle to video:

```
python lakeside.py --record out.mp4
```

## Configuration

Edit the constants at the top of `lakeside.py`, for example `HANDLE` for the account name in the corner of the video, and `DOT_RADIUS` and `GAP` for dot size and spacing. Recorded videos are not included in the repo.

## Built with

Python, pygame, numpy, imageio

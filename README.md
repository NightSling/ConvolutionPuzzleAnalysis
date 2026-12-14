# Image Analyser

A desktop tool for finding what changes across several nearly identical images. It was built for JetBrains Advent Calendar Day 13, where six Christmas dinner snapshots hide a sequence of five changes.

The tool crops and aligns the snapshots, marks regions that differ, and shows a combined heatmap. You can reorder the panels, add notes to individual snapshots, and export the annotated board. The order and interpretation of the changes are up to you.

## Run locally

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and a Python installation with Tkinter. Run `python -m tkinter` to check that Tkinter can open a window. On Linux, your distribution may package Tkinter separately.

From the repository root:

```sh
uv sync
uv run image-analyser puzzle.jpg
```

Pass a different image path to analyse another collage. The program defaults to `puzzle.jpg` when you omit the argument.

## Find and annotate changes

1. Press **A** to detect the panels, or drag a rectangle around each snapshot. Use the same framing for all of them. Press **Z** to remove the last crop.
2. Press **Enter** to build the board. The first crop is the alignment reference. The left side shows all detected regions overlaid on a reference image and, with three or more panels, a combined heatmap.
3. Drag panel headers to reorder the snapshots. Select a panel and use the arrow keys to move it one position at a time.
4. Click inside a snapshot to add a note. Double-click an existing note to edit it. Use **Thresh −** and **Thresh +** to tune sensitivity, or **H** to toggle boxes.
5. Press **S** to save `combined_timeline_notes.png` in the working directory. Saving again replaces that file.

Use the mouse wheel to zoom, middle or right drag to pan, **0** to fit the image, and **1** for actual pixels. Press **B** to return to crop selection.

## How the comparison works

OpenCV detects similarly sized rectangles after thresholding and morphological cleanup. Each crop is resized to the reference dimensions if needed. The program estimates a translation with phase correlation on blurred grayscale crops and keeps a shifted version only when it reduces the average absolute error.

For the comparison itself, OpenCV filters each colour crop with a symmetric 5×5 Gaussian kernel. NumPy computes the maximum minus the minimum across all panels at each pixel and colour channel, then takes the largest channel range. A threshold, dilation, and contour extraction turn that score into boxes. The heatmap uses a separately normalized view of the score.

The comparison assumes similar framing. Rotations, exposure changes, compression artifacts, and inaccurate crops can create extra boxes. The heatmap shows where a difference occurred somewhere in the stack. It does not infer what moved or when it disappeared.

## Puzzle files

- `puzzle.jpg` contains the dinner panels and is the default input.
- `full_puzzle.jpg` contains the full puzzle and menu.
- `combined_timeline_notes.png` contains the annotated solution board and includes spoilers.
- [`src/image_analyser/__init__.py`](src/image_analyser/__init__.py) contains the OpenCV pipeline and Tkinter interface.

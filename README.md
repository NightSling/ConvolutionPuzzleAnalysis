# Image Analyser

I built this to solve **JetBrains Advent Calendar 🎄 Day 13 — Advent Sunday Special 😋**. The puzzle gives you six illustrations of the same Christmas dinner and a menu with five change columns. One detail disappears at each step. Find what changed and when, then read one letter from the matching menu row and column.

The snapshots are busy enough that I kept searching the whole table again every time I switched panels. A candle flame and the top of a cake were especially easy to miss. I wanted the computer to tell me *where to look*, then I could decide what had gone missing and arrange the snapshots myself.

## The puzzle

[![JetBrains Day 13 puzzle showing six Christmas dinner snapshots and the menu used to decode the answer](docs/day-13-puzzle.jpg)](full_puzzle.jpg)

*Puzzle and illustrations by JetBrains. Open the image for the [original Day 13 puzzle sheet](full_puzzle.jpg), including the menu. For background on the series, see the [JetBrains Academy Advent Calendar announcement from 2024](https://blog.jetbrains.com/education/2024/12/23/jetbrains-academy-december-digest-2/).*

## What I built

[![Annotated Image Analyser board with the combined heatmap at left and the six dinner snapshots arranged in order at right](docs/day-13-board.jpg)](combined_timeline_notes.png)

*The exported board. The top-left tile marks change regions on a reference snapshot. The lower-left heatmap shows the size of the difference at every pixel. The other six tiles are the reordered snapshots with my notes.*

1. **Crop the six snapshots.** Auto-detect sweeps brightness thresholds, uses morphological closing and opening to clean up the masks, and clusters similarly sized rectangles. I can draw crops by hand if it picks the wrong edges.
2. **Line up the crops.** The app resizes them to match the first crop and uses phase correlation on blurred grayscale copies to estimate translation. It tries both signs of the shift and keeps a warp only if it lowers the mean absolute error against the reference.
3. **Filter and compare.** OpenCV convolves each colour crop with a normalized 5×5 Gaussian kernel. That softens fine texture and small registration errors. At each pixel and BGR channel, NumPy subtracts the smallest filtered value across the six images from the largest. It then takes the largest channel range. This gives the strongest absolute difference between any two panels at that pixel without explicitly comparing all 15 pairs.
4. **Turn scores into regions.** The app ignores a six-pixel border, then thresholds the score, dilates the mask twice, and boxes the remaining contours. The threshold is adjustable. The heatmap uses the score before thresholding, so it also shows weaker differences.
5. **Read the timeline.** All six snapshots share the same marked regions. I reordered the snapshots by what was still on the table and annotated each newly missing detail. The heatmap gave me locations. The ordered snapshots gave me the menu column for each location.

<details>
<summary>Spoiler — five changes and the code</summary>

| Annotated panel | New change | Menu row | Change column | Letter |
| --- | --- | --- | ---: | :---: |
| #1 | Full table | — | — | — |
| #2 | Top layer of the yellow cake disappears | Yellow cake | 1 | Q |
| #3 | Center-right red wine glass disappears | Red wine glass | 2 | M |
| #4 | Cookie disappears from the saucer | Cookie | 3 | V |
| #5 | Left candle loses its flame | Candles | 4 | H |
| #6 | Egg plate below the pink cake disappears | Egg plate | 5 | L |

The code is **QMVHL**.

</details>

## Run it

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and Tkinter. Run `python -m tkinter` to check that Tkinter opens a window.

```sh
uv sync
uv run image-analyser puzzle.jpg
```

1. Press **A** to detect the panels or drag one crop around each snapshot. Use **Z** to undo a crop and **Enter** to build the board.
2. Drag panel headers to reorder the snapshots. You can also select a panel and use the left and right arrow keys.
3. Click a point on a snapshot to add a note. Double-click an existing note to edit it. Use **Thresh −** and **Thresh +** to tune the boxes, or **H** to toggle them.
4. Press **S** to export `combined_timeline_notes.png` in the working directory. Saving again replaces that file.

Use the mouse wheel to zoom, middle or right drag to pan, **0** to fit the image, **1** for actual pixels, and **B** to return to crop selection.

The [Python source](src/image_analyser/__init__.py) contains the OpenCV pipeline and Tkinter board. You can pass another collage as the image argument. Similar framing and consistent lighting help because the alignment only estimates translation.

"""Placement of consecutive registration stages on the acquisition pixel grid."""

import numpy as np


def common_rectangle(directory, members, shape, count, cancel):
    """Largest rectangle finite in every member and frame of the preceding stage."""
    valid = np.ones(shape, dtype=bool)
    for j in range(len(members)):
        movie = np.load(directory / f"output-{j}.npy", mmap_mode="r")
        if movie.shape != (count, *shape):
            raise ValueError(f"Unexpected intermediate movie dimensions for {members[j]}.")
        for frame in movie:
            cancel()
            valid &= np.isfinite(frame)
    if valid.all():
        return slice(0, shape[0]), slice(0, shape[1])
    # Each histogram bar gives the height of the finite run ending at this row.
    heights = np.zeros(shape[1], dtype=int)
    best_area = 0
    best = None
    for row, mask in enumerate(valid):
        cancel()
        heights = np.where(mask, heights + 1, 0)
        stack = []
        for x, height in enumerate([*heights.tolist(), 0]):
            left = x
            while stack and stack[-1][1] > height:
                left, h = stack.pop()
                area = h * (x - left)
                if area > best_area:
                    best_area = area
                    best = slice(row + 1 - h, row + 1), slice(left, x)
            if height and (not stack or stack[-1][1] < height):
                stack.append((left, height))
    if best is None:
        raise ValueError("No common finite image area remains for the next registration stage.")
    return best

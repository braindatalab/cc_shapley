from typing import Tuple

import numpy as np
import matplotlib.colors as mcolors

def red_blue_scheme(
        vmin=-1.0,
        vmax=1.0,
        red_blue_boundary: float=0.3,
    ) -> Tuple[mcolors.Colormap, mcolors.Normalize]:
    def colornorm(z, vmin=vmin, vmax=vmax):
        return (z-vmin) / (vmax-vmin)
    colors = [
        (colornorm(vmin), 'violet'),  # v < -1
        (colornorm(-red_blue_boundary), 'blue'),    # -1 < v < 0
        (colornorm(0.0),  'black'),   # v = 0
        (colornorm(red_blue_boundary),  'red'),     # 0 < v < 1
        (colornorm(vmax),  'orange'),   # v > 1
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'custom_div',
        colors,
        N=256,
    )
    cmap.set_bad(color='grey')
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    return cmap, norm
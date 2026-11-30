
import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import cv2
import numpy as np
from PIL import Image

p = _P(r'E11_EDGE_P1\assets\data\q00.jpg')
im = Image.open(p).convert('RGB')
pil = np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.float32)
img = cv2.imread(p)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rep(name, x):
    d = np.abs(pil - x)
    print(name, 'max', float(d.max()), 'mean', float(d.mean()), 'p99', float(np.percentile(d, 99)))


for name, flag in [('LINEAR', cv2.INTER_LINEAR), ('AREA', cv2.INTER_AREA),
                   ('CUBIC', cv2.INTER_CUBIC), ('LANCZOS4', cv2.INTER_LANCZOS4)]:
    rep(name, cv2.resize(rgb, (112, 112), interpolation=flag))

# two-stage variants
for mid_h in [224, 200, 160]:
    mid = cv2.resize(rgb, (112, mid_h), interpolation=cv2.INTER_AREA)
    rep('AREA_H%d_THEN_LINEAR' % mid_h, cv2.resize(mid, (112, 112), interpolation=cv2.INTER_LINEAR))
for mid_w in [200, 224]:
    mid = cv2.resize(rgb, (mid_w, 112), interpolation=cv2.INTER_LINEAR)
    rep('LINEAR_W%d_THEN_AREA' % mid_w, cv2.resize(mid, (112, 112), interpolation=cv2.INTER_AREA))

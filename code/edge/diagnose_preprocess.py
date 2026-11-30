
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
pil = np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
img = cv2.imread(p)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
cv = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
d = np.abs(pil - cv)
print('PIL_CV_RAW_MAX', float(d.max()), 'MEAN', float(d.mean()), 'P99', float(np.percentile(d, 99)))
idx = np.unravel_index(np.argmax(d), d.shape)
print('MAX_AT', idx, 'PIL', float(pil[idx]), 'CV', float(cv[idx]))
# PIL resize with nearest and area for comparison
for name, res in [('NEAREST', Image.Resampling.NEAREST), ('BICUBIC', Image.Resampling.BICUBIC), ('LANCZOS', Image.Resampling.LANCZOS)]:
    a = np.asarray(im.resize((112, 112), res), dtype=np.float32) / 255.0
    print(name, 'max', float(np.abs(a - cv).max()), 'mean', float(np.abs(a - cv).mean()))

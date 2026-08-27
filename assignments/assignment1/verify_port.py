"""Check that the Python 3 port preserved assignment 1's provided helpers.

The classifiers in cs231n/classifiers/ are stubs for you to fill in, so this
covers the code the course ships complete: the HOG/colour feature extractors
(which had an integer-division slice fix), the gradient checker, and the
visualisation helper.

Run from this directory:  uv run python verify_port.py
"""
import numpy as np

from cs231n.features import hog_feature, color_histogram_hsv, extract_features, rgb2gray
from cs231n.gradient_check import eval_numerical_gradient, eval_numerical_gradient_array
from cs231n.vis_utils import visualize_grid

failures = []


def ok(name, cond, extra=''):
  print('  [%s] %-46s %s' % ('ok  ' if cond else 'FAIL', name, extra))
  if not cond:
    failures.append(name)


rng = np.random.RandomState(0)

print('feature extractors (hog_feature has the cx//2 slice fix):')
img = rng.randint(0, 256, size=(32, 32, 3)).astype(np.float64)
h = hog_feature(img)
# 32x32 image, 8x8 cells, 9 orientations -> 4 x 4 x 9 = 144
ok('hog_feature returns finite 144-vector',
   h.shape == (144,) and np.all(np.isfinite(h)), 'shape=%s' % (h.shape,))

ch = color_histogram_hsv(img, nbin=10)
ok('color_histogram_hsv returns finite 10-vector',
   ch.shape == (10,) and np.all(np.isfinite(ch)), 'shape=%s' % (ch.shape,))

g = rgb2gray(img)
ok('rgb2gray returns (32, 32)', g.shape == (32, 32))

imgs = rng.randint(0, 256, size=(5, 32, 32, 3)).astype(np.float64)
feats = extract_features(imgs, [hog_feature, lambda i: color_histogram_hsv(i, nbin=10)])
ok('extract_features stacks 5 x 154', feats.shape == (5, 154), 'shape=%s' % (feats.shape,))
ok('extract_features is finite', bool(np.all(np.isfinite(feats))))

print('gradient checker (provided infrastructure):')
# f(x) = sum(x**2)  =>  grad = 2x
x = rng.randn(4, 5)
num = eval_numerical_gradient(lambda v: np.sum(v ** 2), x, verbose=False)
err = np.max(np.abs(num - 2 * x) / np.maximum(1e-12, np.abs(num) + np.abs(2 * x)))
ok('eval_numerical_gradient on sum(x^2)', err < 1e-6, 'rel_err=%.3e' % err)

dout = rng.randn(4, 5)
num_a = eval_numerical_gradient_array(lambda v: v ** 3, x, dout)
err_a = np.max(np.abs(num_a - 3 * x ** 2 * dout) /
               np.maximum(1e-12, np.abs(num_a) + np.abs(3 * x ** 2 * dout)))
ok('eval_numerical_gradient_array on x^3', err_a < 1e-6, 'rel_err=%.3e' % err_a)

print('visualisation helper:')
grid = visualize_grid(rng.randn(16, 8, 8, 3))
ok('visualize_grid produces a 2-D/3-D image', grid.ndim in (2, 3), 'shape=%s' % (grid.shape,))

print()
if failures:
  print('FAILED: ' + ', '.join(failures))
  raise SystemExit(1)
print('All assignment 1 checks passed.')

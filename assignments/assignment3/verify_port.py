"""Numerical check that the Python 3 port preserved the provided fast layers.

The assignment's own layers.py is a stub for you to fill in, so this exercises
only the code the course ships complete -- which is exactly where the
integer-division changes landed (fast_layers.py, im2col.py, im2col_cython.pyx).

Run from this directory:  uv run python verify_port.py
"""
import numpy as np

from cs231n.fast_layers import (
    conv_forward_im2col, conv_forward_strides, conv_backward_strides,
    conv_backward_im2col, max_pool_forward_fast, max_pool_backward_fast,
    max_pool_forward_reshape, max_pool_forward_im2col,
)
from cs231n.gradient_check import (eval_numerical_gradient,
                                   eval_numerical_gradient_array)

failures = []


def check(name, got, want, tol=1e-7):
  denom = np.maximum(1e-12, np.abs(got) + np.abs(want))
  err = np.max(np.abs(got - want) / denom)
  status = 'ok  ' if err < tol else 'FAIL'
  if err >= tol:
    failures.append(name)
  print('  [%s] %-42s rel_err = %.3e' % (status, name, err))


def conv_naive(x, w, b, conv_param):
  stride, pad = conv_param['stride'], conv_param['pad']
  N, C, H, W = x.shape
  F, _, HH, WW = w.shape
  Hout = 1 + (H + 2 * pad - HH) // stride
  Wout = 1 + (W + 2 * pad - WW) // stride
  xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
  out = np.zeros((N, F, Hout, Wout))
  for n in range(N):
    for f in range(F):
      for i in range(Hout):
        for j in range(Wout):
          window = xp[n, :, i * stride:i * stride + HH, j * stride:j * stride + WW]
          out[n, f, i, j] = np.sum(window * w[f]) + b[f]
  return out


def pool_naive(x, pool_param):
  ph, pw = pool_param['pool_height'], pool_param['pool_width']
  stride = pool_param['stride']
  N, C, H, W = x.shape
  Hout = (H - ph) // stride + 1
  Wout = (W - pw) // stride + 1
  out = np.zeros((N, C, Hout, Wout))
  for n in range(N):
    for c in range(C):
      for i in range(Hout):
        for j in range(Wout):
          out[n, c, i, j] = np.max(
              x[n, c, i * stride:i * stride + ph, j * stride:j * stride + pw])
  return out


rng = np.random.RandomState(0)

# Deliberately non-square (H != W) so a transposed axis shows up as an error.
print('conv forward (stride 1, pad 1, non-square input):')
x = rng.randn(3, 4, 8, 10)
w = rng.randn(5, 4, 3, 3)
b = rng.randn(5)
cp = {'stride': 1, 'pad': 1}
want = conv_naive(x, w, b, cp)
check('conv_forward_im2col vs naive', conv_forward_im2col(x, w, b, cp)[0], want)
check('conv_forward_strides vs naive', conv_forward_strides(x, w, b, cp)[0], want)

print('conv forward (stride 2, pad 1 -- exercises // in shape math):')
w2 = rng.randn(5, 4, 4, 4)
cp2 = {'stride': 2, 'pad': 1}
want2 = conv_naive(x, w2, b, cp2)
check('conv_forward_im2col stride2 vs naive', conv_forward_im2col(x, w2, b, cp2)[0], want2)
check('conv_forward_strides stride2 vs naive', conv_forward_strides(x, w2, b, cp2)[0], want2)

print('conv backward (numerical gradient):')
out, cache = conv_forward_strides(x, w, b, cp)
dout = rng.randn(*out.shape)
dx, dw, db = conv_backward_strides(dout, cache)
check('dx conv_backward_strides', dx,
      eval_numerical_gradient_array(lambda v: conv_forward_strides(v, w, b, cp)[0], x, dout), 1e-6)
check('dw conv_backward_strides', dw,
      eval_numerical_gradient_array(lambda v: conv_forward_strides(x, v, b, cp)[0], w, dout), 1e-6)
check('db conv_backward_strides', db,
      eval_numerical_gradient_array(lambda v: conv_forward_strides(x, w, v, cp)[0], b, dout), 1e-6)

out_i, cache_i = conv_forward_im2col(x, w, b, cp)
dx_i, dw_i, db_i = conv_backward_im2col(dout, cache_i)
check('dx conv_backward_im2col', dx_i,
      eval_numerical_gradient_array(lambda v: conv_forward_im2col(v, w, b, cp)[0], x, dout), 1e-6)

print('max pool (reshape path: pool == stride, divides evenly):')
xp_ = rng.randn(3, 4, 8, 10)
pp = {'pool_height': 2, 'pool_width': 2, 'stride': 2}
want_p = pool_naive(xp_, pp)
check('max_pool_forward_reshape vs naive', max_pool_forward_reshape(xp_, pp)[0], want_p)
check('max_pool_forward_fast vs naive', max_pool_forward_fast(xp_, pp)[0], want_p)

print('max pool (im2col path: 3x3 pool, stride 2):')
xq = rng.randn(3, 4, 9, 11)
pq = {'pool_height': 3, 'pool_width': 3, 'stride': 2}
want_q = pool_naive(xq, pq)
check('max_pool_forward_im2col vs naive', max_pool_forward_im2col(xq, pq)[0], want_q)
check('max_pool_forward_fast (im2col) vs naive', max_pool_forward_fast(xq, pq)[0], want_q)

print('max pool backward (numerical gradient):')
outp, cachep = max_pool_forward_fast(xp_, pp)
doutp = rng.randn(*outp.shape)
dxp = max_pool_backward_fast(doutp, cachep)
check('dx max_pool_backward_fast', dxp,
      eval_numerical_gradient_array(lambda v: max_pool_forward_fast(v, pp)[0], xp_, doutp), 1e-6)

print('shape sanity (integer, not float, dimensions):')
o = conv_forward_strides(x, w2, b, cp2)[0]
print('  [%s] conv stride-2 output shape %s (expected (3, 5, 4, 5))'
      % ('ok  ' if o.shape == (3, 5, 4, 5) else 'FAIL', (o.shape,)))
if o.shape != (3, 5, 4, 5):
  failures.append('conv stride-2 output shape')

print('image_compat shim (scipy.misc.imread/imresize replacement):')
from cs231n.image_compat import imread, imresize
from PIL import Image as _PILImage

_raw = _PILImage.open('kitten.jpg')
_W, _H = _raw.size                      # PIL reports (width, height)
kit = imread('kitten.jpg')
check_shape = kit.shape == (_H, _W, 3)
print('  [%s] imread gives (H, W, 3) row-major             shape=%s expected=%s'
      % ('ok  ' if check_shape else 'FAIL', (kit.shape,), ((_H, _W, 3),)))
if not check_shape:
  failures.append('imread shape')

# Non-square target: this is what catches a (H, W) vs (W, H) mix-up.
small = imresize(kit, (64, 128))
axis_ok = small.shape == (64, 128, 3)
print('  [%s] imresize((64, 128)) is height 64, width 128  shape=%s'
      % ('ok  ' if axis_ok else 'FAIL', (small.shape,)))
if not axis_ok:
  failures.append('imresize axis order')

sq = imresize(kit, (64, 64))
print('  [%s] imresize square + uint8 dtype                dtype=%s'
      % ('ok  ' if sq.shape == (64, 64, 3) and sq.dtype == np.uint8 else 'FAIL', sq.dtype))
if not (sq.shape == (64, 64, 3) and sq.dtype == np.uint8):
  failures.append('imresize square/dtype')


# ---------------------------------------------------------------------------
# assignment3-specific: the two course-provided functions the port touched.
# `layers.py`/`rnn_layers.py` are mostly student stubs, but temporal_softmax_loss
# and decode_captions ship complete, and both run without any downloaded data.
# ---------------------------------------------------------------------------
print()
print('assignment3: captioning helpers')

from cs231n.rnn_layers import temporal_softmax_loss
from cs231n.coco_utils import decode_captions

# temporal_softmax_loss divides by N (true division, deliberately left as `/`);
# under Python 2 with an integer N this was already float because loss is float,
# but the analytic dx is what a `//` slip would have silently zeroed.
np.random.seed(0)
N, T, V = 7, 5, 11
x = np.random.randn(N, T, V)
y = np.random.randint(V, size=(N, T))
mask = np.random.rand(N, T) > 0.3

loss, dx = temporal_softmax_loss(x, y, mask)
dx_num = eval_numerical_gradient(lambda xx: temporal_softmax_loss(xx, y, mask)[0],
                                 x, verbose=False)
check('temporal_softmax_loss dx vs numeric', dx, dx_num)

# A loss that is not averaged over the minibatch (an integer-division or
# missing-/N slip) would land far from ln(V) per unmasked timestep.
expected = -np.log(1.0 / V) * mask.sum() / N
uniform_loss, _ = temporal_softmax_loss(np.zeros((N, T, V)), y, mask)
print('  [%s] temporal_softmax_loss uniform-scores loss  %.4f (expected %.4f)' %
      ('ok  ' if abs(uniform_loss - expected) < 1e-9 else 'FAIL', uniform_loss, expected))
if not abs(uniform_loss - expected) < 1e-9:
  failures.append('temporal_softmax_loss scale')

# decode_captions: py3 dict/str behaviour, plus the singleton 1-D path.
idx_to_word = ['<NULL>', '<START>', '<END>', 'a', 'cat', 'sits']
caps = np.array([[1, 3, 4, 5, 2], [1, 3, 4, 2, 0]])
got = decode_captions(caps, idx_to_word)
want = ['<START> a cat sits <END>', '<START> a cat <END>']
print('  [%s] decode_captions batch                     %r' %
      ('ok  ' if got == want else 'FAIL', got))
if got != want:
  failures.append('decode_captions batch')

got1 = decode_captions(caps[0], idx_to_word)
print('  [%s] decode_captions singleton (1-D input)     %r' %
      ('ok  ' if got1 == want[0] else 'FAIL', got1))
if got1 != want[0]:
  failures.append('decode_captions singleton')


print()
if failures:
  print('FAILED: ' + ', '.join(failures))
  raise SystemExit(1)
print('All assignment 3 checks passed.')

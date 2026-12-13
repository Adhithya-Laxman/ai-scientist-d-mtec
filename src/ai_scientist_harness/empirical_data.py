"""Explicit, hash-pinned raw numeric datasets for solver experiments."""
import json
import math
import re

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, read_json, require_private


def load_data(repo, descriptor):
    if not isinstance(descriptor, dict) or set(descriptor) != {'path', 'sha256'}:
        raise PipelineError('Empirical data require a frozen path and hash.')
    path = (repo / descriptor['path']).resolve()
    if not path.is_relative_to(repo / 'results'):
        raise PipelineError('Empirical snapshots must be private result artifacts.')
    require_private(repo, [path])
    if file_hash(path) != descriptor['sha256']:
        raise PipelineError('Empirical dataset snapshot changed.')
    value = read_json(path)
    variables = value.get('variables', {})
    if (value.get('schema_version') != 1 or not variables or len(variables) > 64
            or not isinstance(value.get('catalog'), str) or len(value['catalog']) > 12000):
        raise PipelineError('Invalid empirical dataset catalog.')
    for name, column in variables.items():
        if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', name)
                or not isinstance(column, list) or not 1 <= len(column) <= 2000
                or any(x is not None and (type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e100) for x in column)):
            raise PipelineError('Empirical columns must be bounded numeric vectors with explicit missing values.')
    return value


def solver_text(data, *, calculator, columns=None):
    if calculator:
        return INSTRUCTIONS + '\n' + data['catalog']
    source = data['variables']
    if columns is not None:
        if (not isinstance(columns, list) or not columns or any(not isinstance(n, str) for n in columns)
                or len(set(columns)) != len(columns) or not set(columns) <= set(source)):
            raise PipelineError('A scoped empirical payload needs unique known columns.')
        source = {name: source[name] for name in columns}
    # Integral observations need no decimal suffix; preserve negative zero and every value.
    variables = {name: [int(x) if type(x) is float and x.is_integer()
        and not (x == 0 and math.copysign(1, x) < 0) and len(str(int(x))) < len(repr(x))
        else x for x in values] for name, values in source.items()}
    return ('VERIFIED RAW OBSERVATIONS (separate data-enabled experiment):\n'
            'These are raw observations, not fitted results or solutions. '
            'Each named vector retains its original row order; null means missing, not zero. '
            'Only align rows within the relevant dataset. '
            'Data access does not enable any additional tools.\n' + data['catalog'] + '\n' +
            ('Full observations attached for this target: '+', '.join(columns)+'. Other catalog entries are inventory only.\n' if columns is not None else '') +
            json.dumps(variables, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


def _fit(y, columns):
    import numpy as np
    if (not isinstance(y, list) or not 2 <= len(y) <= 2000
            or not isinstance(columns, list) or not 1 <= len(columns) <= 12
            or any(not isinstance(c, list) or len(c) != len(y) for c in columns)):
        raise ValueError('OLS expects y and 1–12 equally sized regressor columns, at most 2000 rows')
    if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e100
           for column in [y, *columns] for v in column):
        raise ValueError('OLS inputs must be finite numbers')
    Y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), *columns])
    n, k = X.shape
    if n <= k:
        raise ValueError('OLS needs positive residual degrees of freedom')
    # Scaling preserves coefficients and covariance while avoiding squared condition numbers.
    scale = np.linalg.norm(X, axis=0)
    if np.any(scale == 0):
        raise ValueError('OLS regressors must have full rank')
    Z = X / scale
    inverse = np.linalg.pinv(Z)
    if np.linalg.matrix_rank(Z) != k:
        raise ValueError('OLS regressors must have full rank')
    b = (inverse @ Y) / scale
    u = Y - X @ b
    sse = float(u @ u)
    bread = (inverse @ inverse.T) / np.outer(scale, scale)
    cov = bread * sse / (n-k)
    influence = inverse * u
    hc1 = (n/(n-k)) * (influence @ influence.T) / np.outer(scale, scale)
    total = float((Y-Y.mean()) @ (Y-Y.mean()))
    if total == 0:
        raise ValueError('OLS outcome must vary')
    output = [n, n-k, 1-sse/total, sse, b.tolist(),
              np.sqrt(np.maximum(0, np.diag(cov))).tolist(),
              np.sqrt(np.maximum(0, np.diag(hc1))).tolist()]
    return output, u.tolist()


def ols(y, columns):
    """Return n, residual df, R², SSE, coefficients, ordinary SE, HC1 SE."""
    return _fit(y, columns)[0]


def ols_residuals(y, columns):
    return _fit(y, columns)[1]


INSTRUCTIONS = '''
VERIFIED EMPIRICAL DATA ACCESS (separate data-enabled experiment):
The following numeric vectors are already bound as calculator variables. They are
raw observations, not solutions. Do not claim these datasets are unavailable.
Use ```calc blocks to compute the requested estimates, choosing regressors yourself.
ols(y, [x1, x2, ...]) adds an intercept automatically and returns
[n, residual_df, R_squared, SSE, coefficients, ordinary_SE, HC1_robust_SE].
Coefficient/SE order is intercept followed by supplied regressor columns.
ols_residuals(y, [x1, ...]) returns residuals in original row order.
Transform vectors using comprehensions, e.g. z=[log(v) for v in variable].
Assigned values persist across calculator rounds. Use actual calculated numbers
in your final answer; do not submit placeholders or execution instructions alone.
Missing observations are represented by the calculator variable missing. Before
transforming or fitting columns containing missing values, select aligned rows
for the variables in that regression only. For example:
idx=[i for i in range(len(y)) if y[i]!=missing if x[i]!=missing]
yc=[y[i] for i in idx]
xc=[x[i] for i in idx]
ols(yc,[xc])
Do not replace missing observations with zero or drop rows for unrelated variables.
'''

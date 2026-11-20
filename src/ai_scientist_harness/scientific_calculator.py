"""Small numerical scientific operations behind a bounded local process."""

from functools import partial
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys

TIMEOUT = 8


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError('scientific inputs must be finite numbers of magnitude <= 1e12')
    return value


def vector(values, maximum):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= maximum:
        raise ValueError(f'expected 1 to {maximum} numbers')
    return [number(value) for value in values]


def checked(value):
    if isinstance(value, list) and len(value) <= 16:
        return [checked(item) for item in value]
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
        raise ValueError('scientific result is not a finite supported number')
    return value


def compute(operation, arguments):
    if operation in {'poly_roots', 'poly_diff', 'poly_integral'}:
        expected = 3 if operation == 'poly_integral' else 1
        if len(arguments) != expected:
            raise ValueError('incorrect scientific argument count')
        coefficients = vector(arguments[0], 9)
        degree = len(coefficients) - 1
        if operation == 'poly_diff':
            return [coefficient * (degree - i) for i, coefficient in enumerate(coefficients[:-1])] or [0]
        if operation == 'poly_integral':
            lower, upper = number(arguments[1]), number(arguments[2])
            return sum(c * (upper ** (degree-i+1) - lower ** (degree-i+1)) / (degree-i+1)
                       for i, c in enumerate(coefficients))
        if not any(coefficients):
            raise ValueError('zero polynomial has infinitely many roots')
        import sympy as sp
        # Numeric constructors only: SymPy's string parsers are not a safe model-input boundary.
        polynomial = sp.Poly.from_list([sp.Rational(c) for c in coefficients], sp.Symbol('x'))
        return [float(root) for root in polynomial.real_roots()]
    if operation == 'linear_solve':
        if len(arguments) != 2:
            raise ValueError('linear_solve needs matrix and target')
        matrix, target = arguments
        target = vector(target, 8)
        if not isinstance(matrix, (list, tuple)) or len(matrix) != len(target):
            raise ValueError('expected a square matrix matching target')
        rows = [vector(row, 8) for row in matrix]
        if any(len(row) != len(target) for row in rows):
            raise ValueError('expected a square matrix matching target')
        import sympy as sp
        from sympy.matrices.exceptions import NonInvertibleMatrixError
        try:
            solution = sp.Matrix([[sp.Rational(c) for c in row] for row in rows]).LUsolve(
                sp.Matrix([sp.Rational(c) for c in target]))
        except NonInvertibleMatrixError:
            raise ValueError('matrix is singular; no unique solution') from None
        return [float(value) for value in solution]
    if operation in {'normal_cdf', 'normal_ppf'}:
        if not 1 <= len(arguments) <= 3:
            raise ValueError('expected value, optional mean and standard deviation')
        value, mean, sd = [number(x) for x in arguments] + [0, 1][len(arguments)-1:]
        if sd <= 0 or operation == 'normal_ppf' and not 0 < value < 1:
            raise ValueError('expected positive standard deviation and probability in (0,1) for normal_ppf')
        distribution = NormalDist(mean, sd)
        return distribution.cdf(value) if operation == 'normal_cdf' else distribution.inv_cdf(value)
    raise ValueError('unsupported scientific operation')


def calculate(operation, *arguments):
    request = json.dumps(dict(operation=operation, arguments=arguments), allow_nan=False)
    if len(request) > 8000:
        raise ValueError('scientific request too large')
    try:
        result = subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve())],
            input=request, text=True, capture_output=True, timeout=TIMEOUT, cwd='/',
            env={'PATH':os.defpath, 'LANG':'C.UTF-8', 'PYTHONDONTWRITEBYTECODE':'1'})
    except subprocess.TimeoutExpired:
        raise ValueError('scientific calculation timed out') from None
    except OSError:
        raise ValueError('scientific process unavailable') from None
    if result.returncode or len(result.stdout) > 4096:
        raise ValueError('scientific process failed or exceeded resource limits')
    try:
        response = json.loads(result.stdout)
        if response.get('error'):
            raise ValueError(response['error'])
        return checked(response['value'])
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        raise ValueError('invalid scientific process result') from None


FUNCTIONS = {name:partial(calculate, name) for name in (
    'poly_roots', 'poly_diff', 'poly_integral', 'linear_solve', 'normal_cdf', 'normal_ppf')}


if __name__ == '__main__':
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    resource.setrlimit(resource.RLIMIT_AS, (512*1024**2, 512*1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    try:
        request = json.loads(sys.stdin.read(8001))
        value = checked(compute(request['operation'], request['arguments']))
        print(json.dumps(dict(value=value), allow_nan=False))
    except (ValueError, TypeError, KeyError, ArithmeticError, ImportError) as error:
        print(json.dumps(dict(error=str(error)[:240])))

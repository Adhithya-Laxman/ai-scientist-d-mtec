"""Shared bounded arithmetic, scientific and statistical tools for ```calc blocks.

The source is parsed with ``ast`` and walked by a small interpreter that knows
numbers, lists/tuples, comprehensions, a fixed set of math/finance functions
and variable assignment. Nothing is passed to ``eval``/``exec``; attribute
access, imports, strings, definitions and loops are rejected, and sizes are
bounded so a model cannot stall the run.
"""

import ast
import math
import operator
import re

from .scientific_calculator import FUNCTIONS as SCIENTIFIC_FUNCTIONS
from .empirical_data import ols, ols_residuals

MAX_SOURCE = 4000
MAX_STATEMENTS = 200
MAX_STEPS = 50_000
MAX_SEQUENCE = 10_000
MAX_MAGNITUDE = 1e100
MAX_BLOCKS = 8
BLOCK = re.compile(r"```calc[ \t]*\r?\n(.*?)```", re.DOTALL)
TOOL_VERSION = 'arithmetic-statistics-v1'


def descriptor():
    """Pin the same tool implementation across papers; data access is separate."""
    from pathlib import Path
    from ai_scientist.storage import file_hash, fingerprint
    root = Path(__file__).parent
    names = ['calculation_tools.py', 'scientific_calculator.py', 'empirical_data.py', 'prompts.py']
    return dict(name='Arithmetic + statistics', version=TOOL_VERSION,
                functions=sorted(FUNCTIONS),
                implementation_sha256=fingerprint({name:file_hash(root/name) for name in names}))


class CalculatorError(ValueError):
    """The block is not plain arithmetic or exceeds the calculator's limits."""


def native_draft(record, *, enabled):
    """Project native calc requests into the same bounded block protocol, never answers."""
    calls = record.get('tool_calls')
    if (not enabled or record.get('finish_reason') != 'tool_calls'
            or record.get('error_category') != 'incomplete_answer'
            or not isinstance(calls, list) or not 1 <= len(calls) <= MAX_BLOCKS):
        return None
    blocks = []
    for call in calls:
        function = call.get('function') if isinstance(call, dict) else None
        if (not isinstance(function, dict) or call.get('type') != 'function'
                or function.get('name') != 'calc'):
            return None
        code = function.get('arguments')
        if not isinstance(code, str) or not code.strip() or len(code) > MAX_SOURCE or '```' in code:
            return None
        blocks.append('```calc\n' + code + '\n```')
    return '\n'.join([record.get('answer_markdown', ''), *blocks]).strip()


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculatorError("only numbers are supported")
    if isinstance(value, float) and math.isnan(value):
        raise CalculatorError("result is not a number")
    if abs(value) > MAX_MAGNITUDE:
        raise CalculatorError("number too large")
    return value


def _numbers(values):
    values = list(values)
    if len(values) > MAX_SEQUENCE:
        raise CalculatorError("sequence too long")
    return [_number(value) for value in values]


def _power(base, exponent):
    _number(base), _number(exponent)
    if abs(exponent) > 1000 or (abs(base) > 1 and exponent * math.log10(abs(base)) > 100):
        raise CalculatorError("power too large")
    return base ** exponent


def _npv(rate, cashflows):
    return sum(value / (1 + rate) ** period for period, value in enumerate(_numbers(cashflows)))


def _irr(cashflows):
    flows = _numbers(cashflows)
    low, high = -0.9999, 10.0
    f_low, f_high = _npv(low, flows), _npv(high, flows)
    if f_low * f_high > 0:
        raise CalculatorError("irr has no sign change between -99.99% and 1000%")
    for _ in range(200):
        middle = (low + high) / 2
        f_middle = _npv(middle, flows)
        if f_low * f_middle <= 0:
            high = middle
        else:
            low, f_low = middle, f_middle
    return (low + high) / 2


def _annuity_pv(rate, periods, payment):
    return payment * periods if rate == 0 else payment * (1 - (1 + rate) ** -periods) / rate


def _annuity_fv(rate, periods, payment):
    return payment * periods if rate == 0 else payment * ((1 + rate) ** periods - 1) / rate


def _annuity_payment(rate, periods, present_value):
    return present_value / periods if rate == 0 else present_value * rate / (1 - (1 + rate) ** -periods)


def _range(*args):
    values = range(*(int(_number(value)) for value in args))
    if len(values) > MAX_SEQUENCE:
        raise CalculatorError("range too long")
    return list(values)


FUNCTIONS = {
    "ols": ols, "ols_residuals": ols_residuals,
    **SCIENTIFIC_FUNCTIONS,
    "abs": abs, "round": round, "min": min, "max": max, "len": len,
    "sum": lambda values, start=0: sum(_numbers(values), start),
    "range": _range, "enumerate": lambda values, start=0: list(enumerate(values, int(start))),
    "zip": lambda *values: list(zip(*values)), "pow": _power,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10,
    "floor": math.floor, "ceil": math.ceil,
    "npv": _npv, "irr": _irr, "annuity_pv": _annuity_pv, "annuity_fv": _annuity_fv,
    "annuity_payment": _annuity_payment,
}
CONSTANTS = {"pi": math.pi, "e": math.e}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: _power}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.Eq: operator.eq, ast.NotEq: operator.ne}


class _Interpreter:
    def __init__(self, variables):
        self.variables, self.steps, self.scientific_calls = variables, 0, 0

    def tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise CalculatorError("calculation too long")

    def value(self, node, scope=None):
        self.tick()
        scope = scope or {}
        if isinstance(node, ast.Constant):
            return _number(node.value)
        if isinstance(node, ast.Name):
            for names in (scope, self.variables, CONSTANTS):
                if node.id in names:
                    return names[node.id]
            raise CalculatorError(f"unknown name {node.id!r}")
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, right = self.value(node.left, scope), self.value(node.right, scope)
            return _number(BINARY[type(node.op)](_number(left), _number(right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](_number(self.value(node.operand, scope)))
        if isinstance(node, ast.Compare) and all(type(op) in COMPARE for op in node.ops):
            left = self.value(node.left, scope)
            for op, comparator in zip(node.ops, node.comparators):
                right = self.value(comparator, scope)
                if not COMPARE[type(op)](left, right):
                    return 0
                left = right
            return 1
        if isinstance(node, ast.IfExp):
            return self.value(node.body if self.value(node.test, scope) else node.orelse, scope)
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > MAX_SEQUENCE:
                raise CalculatorError("sequence too long")
            values = [self.value(element, scope) for element in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Subscript):
            sequence, index = self.value(node.value, scope), self.value(node.slice, scope)
            if not isinstance(sequence, (list, tuple)) or not isinstance(index, int):
                raise CalculatorError("only integer indexing of lists is supported")
            try:
                return sequence[index]
            except IndexError:
                raise CalculatorError("index out of range") from None
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords:
                raise CalculatorError("only the listed functions (positional arguments) are allowed")
            if node.func.id in SCIENTIFIC_FUNCTIONS or node.func.id in {'ols', 'ols_residuals'}:
                self.scientific_calls += 1
                if self.scientific_calls > 8:
                    raise CalculatorError("at most eight scientific operations per calc block")
            arguments = [self.value(argument, scope) for argument in node.args]
            try:
                result = FUNCTIONS[node.func.id](*arguments)
            except CalculatorError:
                raise
            except (TypeError, ValueError, ArithmeticError) as error:
                raise CalculatorError(f"{node.func.id}: {error}") from None
            return _number(result) if isinstance(result, (int, float)) else result
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) != 1 or node.generators[0].is_async:
                raise CalculatorError("use one 'for' per comprehension")
            generator = node.generators[0]
            values = self.value(generator.iter, scope)
            if not isinstance(values, (list, tuple)) or len(values) > MAX_SEQUENCE:
                raise CalculatorError("comprehensions iterate over lists or range()")
            results = []
            for item in values:
                inner = dict(scope)
                self.bind(generator.target, item, inner)
                if all(self.value(condition, inner) for condition in generator.ifs):
                    results.append(self.value(node.elt, inner))
            return results
        raise CalculatorError(f"{type(node).__name__} is not allowed")

    def bind(self, target, value, names):
        if isinstance(target, ast.Name):
            if target.id in FUNCTIONS:
                raise CalculatorError(f"{target.id!r} is reserved")
            names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (list, tuple)) or len(value) != len(target.elts):
                raise CalculatorError("cannot unpack")
            for element, item in zip(target.elts, value):
                self.bind(element, item, names)
        else:
            raise CalculatorError("only plain variable names can be assigned")


def evaluate(source, variables=None):
    """Return [(label, value), ...] for each assignment/expression line."""
    if len(source) > MAX_SOURCE:
        raise CalculatorError("block too long")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as error:
        raise CalculatorError(f"syntax error on line {error.lineno}") from None
    except (RecursionError, MemoryError):
        raise CalculatorError("expression nested too deeply") from None
    if len(tree.body) > MAX_STATEMENTS:
        raise CalculatorError("too many lines")
    variables = {} if variables is None else variables
    interpreter, report = _Interpreter(variables), []
    try:
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                value = interpreter.value(statement.value)
                interpreter.bind(statement.targets[0], value, variables)
                report.append((ast.unparse(statement.targets[0]), value))
            elif isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Name) and type(statement.op) in BINARY:
                current = interpreter.value(ast.Name(statement.target.id, ast.Load()))
                value = _number(BINARY[type(statement.op)](current, _number(interpreter.value(statement.value))))
                interpreter.bind(statement.target, value, variables)
                report.append((statement.target.id, value))
            elif isinstance(statement, ast.Expr):
                report.append((ast.unparse(statement.value), interpreter.value(statement.value)))
            else:
                raise CalculatorError(f"{type(statement).__name__} is not allowed")
    except (ArithmeticError, RecursionError, TypeError) as error:
        raise CalculatorError(type(error).__name__) from None
    return report


def _format(value):
    if isinstance(value, float):
        return format(value, ".10g")
    if isinstance(value, (list, tuple)):
        shown = ", ".join(_format(item) for item in value[:20])
        return "[" + shown + (", ..." if len(value) > 20 else "") + "]"
    return str(value)


def extract_blocks(text):
    return [block.strip() for block in BLOCK.findall(text or "")]


def run_blocks(blocks, variables=None):
    """Evaluate blocks with shared variables; errors are reported, never raised."""
    variables = {} if variables is None else variables
    lines = []
    for number, block in enumerate(blocks[:MAX_BLOCKS], 1):
        try:
            for label, value in evaluate(block, variables):
                lines.append(f"{label} = {_format(value)}")
        except CalculatorError as error:
            lines.append(f"block {number}: error: {error}")
    if len(blocks) > MAX_BLOCKS:
        lines.append(f"only the first {MAX_BLOCKS} calc blocks were evaluated")
    return "\n".join(lines)

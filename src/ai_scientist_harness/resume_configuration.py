"""Compare immutable harness inputs while permitting credential-capacity changes."""
from copy import deepcopy


def compatible(previous, current):
    if previous == current:
        return True
    old, new = deepcopy(previous), deepcopy(current)
    a, b = old.pop('scheduler', None), new.pop('scheduler', None)
    if not isinstance(a, dict) or not isinstance(b, dict) or old != new:
        return False
    for scheduler in (a, b):
        count = scheduler.get('independent_users')
        rate = scheduler.get('requests_per_minute_per_user')
        rates = scheduler.get('credential_rates', [rate] * count if type(count) is int else [])
        if (type(count) is not int or not 1 <= count <= 3 or rate != 15
                or rates != [15] * count
                or set(scheduler) - {'independent_users', 'requests_per_minute_per_user', 'credential_rates'}):
            return False
    return True

"""Claim actual request starts; delayed timers must never spend old time slots."""
import fcntl


def claim_start(limiter):
    now = limiter.clock()
    if limiter.state_file is not None:
        limiter.state_file.parent.mkdir(parents=True, exist_ok=True)
        with limiter.state_file.open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            saved = stream.read().strip()
            ready = max(float(saved) if saved else 0, limiter.cooldown_until())
            if ready > now:return ready - now
            stream.seek(0);stream.truncate()
            stream.write(str(now + limiter.interval));stream.flush()
    else:
        ready = max(limiter.next_start, limiter.cooldown_until())
        if ready > now:return ready - now
        limiter.next_start = now + limiter.interval
    return 0


async def wait_for_start(limiter):
    limiter.waiting += 1
    try:
        async with limiter.lock:
            while True:
                delay = claim_start(limiter)
                if not delay:return
                # Recheck shared state after waking; another worker may have claimed the start.
                await limiter.sleep(delay)
    finally:
        limiter.waiting -= 1


async def wait_for_credential(execution):
    while True:
        start = execution._credential_index % len(execution._credentials)
        candidates = execution._credentials[start:] + execution._credentials[:start]
        delays = []
        for key,limiter in sorted(candidates,key=lambda entry:entry[1].ready_at()):
            delay = claim_start(limiter)
            if not delay:
                execution._credential_index += 1
                return key,limiter
            delays.append(delay)
        await execution.sleep(min(delays))

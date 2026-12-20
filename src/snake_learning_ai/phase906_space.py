"""Spatial diagnostics on the internal 20x20 board, never policy inputs."""
from .game import DIRECTIONS

SIZE = 20
BITS = tuple(1 << i for i in range(400))
FULL = (1 << 400)-1
WEST = sum(BITS[::20])
EAST = WEST << 19
BANDS = (3, 10, 20, 30, 40, 50, 60)
LAGS = (0, 1, 3, 5, 10, 20, 30, 50)


def band(n):
    return max(k for k in BANDS if k <= n)


def cell(xy):
    return xy[1]*SIZE+xy[0]


def neighbors(x):
    return ((x >> 20) | (x << 20) | ((x & ~WEST) >> 1) | ((x & ~EAST) << 1)) & FULL


def flood(start, allowed):
    reached = start
    while True:
        new = reached | (neighbors(reached) & allowed)
        if new == reached:
            return reached
        reached = new


def options(body, direction):
    """Noncolliding moves including a vacated tail, relative action bits."""
    x, y = body[0] % 20, body[0] // 20
    mask = 0
    for a, turn in enumerate((0, -1, 1)):
        dx, dy = DIRECTIONS[(direction+turn) % 4]
        i, j = x+dx, y+dy
        if 0 <= i < 20 and 0 <= j < 20 and j*20+i not in body[:-1]:
            mask |= 1 << a
    return mask


def components(empty, reachable):
    sizes = []
    while empty:
        blob = flood(empty & -empty, empty)
        sizes.append((blob.bit_count(), bool(blob & reachable)))
        empty ^= blob
    return sizes


def static(body, direction, food):
    head, tail = BITS[body[0]], BITS[body[-1]]
    empty = FULL ^ sum(BITS[k] for k in body)
    reached = flood(head, empty)
    free = reached ^ head
    count = free.bit_count()
    sizes = components(empty, free)
    mask = options(body, direction)
    return dict(free=count, ratio=count/(400-len(body)) if empty else None,
                components=len(sizes), accessible=sum(y for _, y in sizes),
                sizes=[x for x, _ in sizes], split=count < 400-len(body),
                tail=bool(neighbors(reached) & tail), food=food is not None and bool(free & BITS[food]),
                safe=mask.bit_count(), mask=mask, single=mask.bit_count() == 1,
                wall=body[0] % 20 in (0, 19) or body[0] // 20 in (0, 19))


def timed(body, direction, food, *, masks=False):
    """Earliest release of the old body, no growth or new trail. Never reverse or wait."""
    allowed = FULL ^ sum(BITS[k] for k in body)
    n = e = s = w = 0
    fronts = [0]*4
    fronts[direction] = BITS[body[0]]
    n, e, s, w = fronts
    reached = 0
    result = {}
    for t in range(1, 51):
        if t <= len(body):
            allowed |= BITS[body[-t]]
        n, e, s, w = (((n | e | w) >> 20) & allowed,
                      (((e | n | s) & ~EAST) << 1) & allowed,
                      ((s | e | w) << 20) & allowed,
                      (((w | s | n) & ~WEST) >> 1) & allowed)
        reached |= n | e | s | w
        if t in (10, 50):
            if masks:
                result[t] = reached
                continue
            result[f"reach{t}"] = reached.bit_count()
            result[f"tail{t}"] = bool(reached & BITS[body[-1]])
            result[f"food{t}"] = bool(reached & BITS[food])
    return result


def keys(body, direction, food):
    """Injective O2 encoding: direction, head, food and all occupied bits."""
    o2 = (direction, body[0], food, sum(BITS[k] for k in body))
    return o2, (direction, body, food)


def repeat(series):
    first = {}
    for i, item in enumerate(series):
        if item in first:
            return first[item], i-first[item]
        first[item] = i
    return None

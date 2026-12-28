"""Exact arithmetic checks for three proposed fixtures, independent of FT2."""
from fractions import Fraction as Q


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def propagation(cut=False, push=True):
    """Scalar unit masses and unit rest lengths. No contact or global coupling."""
    n = 7
    u = [Q(0)] * n
    v = [Q(0)] * n
    first = [None] * n
    dt = Q(3, 100)
    for t in range(1, 10):
        f = [Q(0)] * n
        if push and t == 1:
            f[0] = 1
        for i in range(n - 1):
            if cut and i == 2:
                continue
            pair = 2 * (u[i + 1] - u[i])
            f[i] += pair
            f[i + 1] -= pair
        # All force terms use the previous substep, including at a cut.
        v = [s + dt * a for s, a in zip(v, f)]
        u = [x + dt * s for x, s in zip(u, v)]
        for i, value in enumerate(u):
            if first[i] is None and value != 0:
                first[i] = t
    return first


def ledger(v, force, driven, dt=Q(3, 100)):
    """One unit-mass component with the FT2 order of operations."""
    internal = dt*force
    external = dt*driven
    drag = -dt*Q(3, 5)*v
    before_damping = v + internal + external + drag
    damping = -dt*Q(35, 100)*before_damping
    v_next = (v + dt*(force + driven - Q(3, 5)*v)) * (1 - Q(35, 100)*dt)
    parts = [(v+v_next)/2 * change for change in (internal, external, drag, damping)]
    require(sum(parts) == (v_next**2 - v**2)/2, "discrete kinetic ledger")
    return parts


def cycles(n, subdivisions, weaken=True):
    """Imposed strain, common total duration and no hidden damage readout."""
    r0, c0 = Q(5,100), Q(8,100)
    def upper(q):
        return c0 * max(Q(1,2), 1-3*q) if weaken else c0
    def ramp(top):
        up = [top*i/subdivisions for i in range(1, subdivisions+1)]
        return up + list(reversed([Q(0)]+up[:-1]))
    schedule = ramp(r0)*n + [Q(0)]*((6-n)*2*subdivisions+2)
    r = q = Q(0)
    for nxt in schedule:
        q += max(Q(0), nxt**3-r**3) / (3*r0**2)
        r = nxt
        require(nxt <= upper(q), "premature fracture in preload")
    require(r == 0 and q == Q(n,60), "preload must end at rest")
    after_preload = upper(q)
    for nxt in ramp(Q(6,100))[:subdivisions]:
        q += max(Q(0), nxt**3-r**3) / (3*r0**2)
        r = nxt
        if r > upper(q):
            return after_preload, True
    return after_preload, False


def main():
    require(propagation(push=False) == [None]*7, "zero action")
    require(propagation() == list(range(1,8)), "one graph hop per step")
    require(propagation(cut=True) == [1,2,3,None,None,None,None], "no crossing a gap")
    print("A: response times", propagation(), "with cut", propagation(cut=True))
    for a in (-2,0,1):
        for b in (-3,0,4):
            for c in (-1,0,5):
                ledger(Q(a,5),Q(b,10),Q(c,20))
    print("B: 27 exact discrete kinetic balances")
    for step_count in (1,5,20,100):
        require(cycles(1,step_count) == (Q(76,1000),False), "intact after one cycle")
        require(cycles(6,step_count) == (Q(56,1000),True), "failure after six cycles")
        for n in (1,6):
            require(cycles(n,step_count,False) == (Q(8,100),False), "no fatigue control")
    print("C: 16 loading checks across four resolutions. Probe after 1 cycle intact, after 6 cycles broken.")


if __name__ == "__main__":
    main()

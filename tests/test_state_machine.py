#! /usr/bin/python3

##--------------------------------------------------------------------\
#   cat_swarm_quantum
#   './cat_swarm_quantum/tests/test_state_machine.py'
#   Checks of the optimizer state machine, run by the CI
#   (.github/workflows/tests.yml) and locally with:
#
#       pip install numpy pandas pytest pytest-timeout
#       pytest
#
#   These tests do NOT check how well the optimizer searches. They check
#   the rules that every run has to follow, whatever the objective function:
#       * the run always ends
#       * 'iter' is the number of objective function calls
#       * the reported best is a location that was really evaluated, and
#         it is the best one that was evaluated
#       * nothing outside the bounds or the constraints is evaluated
#       * a failed evaluation (noError=False) counts, and is never scored
#       * pausing (allow_update=False) and export/import do not change a run
#
#   Every run uses a fixed seed, so a failure can be repeated.
#
#   The same file is used in every optimizer repo. Only the
#   'OPTIMIZER UNDER TEST' block differs.
##--------------------------------------------------------------------\

import contextlib
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'src')
sys.path.insert(0, SRC)

# ------------------------------------------------- OPTIMIZER UNDER TEST
from cat_swarm import swarm as Optimizer   # noqa: E402

def make_params(number_of_inputs):
    # the values used in src/main_test.py
    weights = ([2, 2.2] * number_of_inputs)[:number_of_inputs]     # one weight per input
    return {'NO_OF_PARTICLES': 50, 'WEIGHTS': [weights], 'MR': 0.02, 'SMP': 5, 'SRD': 0.45, 'CDC': 2, 'SPC': True, 'BETA': 0.5}


BOUNDARIES = [1, 2, 3, 4]         # 1 = random, 2 = reflecting, 3 = absorbing, 4 = invisible
INVISIBLE = 4                 # the boundary where agents leave for good, or None
SMALLEST_POPULATION = {'NO_OF_PARTICLES': 1}   # settings for the smallest valid population, or None
PERSONAL_BESTS = ('Pb', 'F_Pb')   # attributes with each agent's best location and its score, or None
EXPORT, IMPORT, IMPORT_TAKES_OBJECTIVE = 'export_swarm', 'import_swarm', False
SEEDED_MODULES = ['cat_swarm']   # modules that create random generators
EXAMPLES = ['main_test.py', 'main_test_details.py']   # scripts in src/ that must run
MAXIT = 300                     # evaluations in an ordinary test run
MAXIT_OVERSHOOT = 0             # evaluations a run may finish after reaching maxit
ENDS_EARLY = False              # True if the search can finish by itself before maxit
FINE_RANGE_PARAMS = None      # extra settings for the test of a very narrow range, or None
# ----------------------------------------------------------------------

SEEDS = [0, 1]
MAX_PASSES = 20000    # passes of the control loop without a new evaluation = a hang

needs_boundary = pytest.mark.skipif(BOUNDARIES == [None], reason='this optimizer has no BOUNDARY setting')
needs_export = pytest.mark.skipif(EXPORT is None, reason='this optimizer has no export')


# ------------------------------------------------------ test problems
def himmelblau(x):
    return [(x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2]


def two_outputs(x):
    # 3 inputs, 2 outputs
    return [(x[0] - 0.5)**2, (x[1] - 0.3)**2 + x[2]]


def sphere(*center):
    return lambda x: [float(sum((a - b)**2 for a, b in zip(x, center)))]


@contextlib.contextmanager
def seeded(seed):
    """Create the optimizer with seeded random generators.
    The optimizer makes its own unseeded generator and draws the starting locations
    with it, so setting 'opt.rng' afterwards is too late for a repeatable run. While
    the optimizer is created, this swaps the generators it imported for seeded ones."""
    saved = []
    for name in SEEDED_MODULES:
        module = sys.modules[name]
        for attr in ('MT19937', 'default_rng'):
            if hasattr(module, attr):
                original = getattr(module, attr)
                saved.append((module, attr, original))
                setattr(module, attr, lambda *args, _original=original: _original(seed))
    try:
        yield
    finally:
        for module, attr, original in saved:
            setattr(module, attr, original)


class Run:
    """One optimizer and a record of every objective function call it makes."""

    def __init__(self, func=himmelblau, lb=(-5, -5), ub=(5, 5), targets=(0,),
                 maxit=MAXIT, tol=1e-12, boundary=None, seed=0, constraint=None,
                 fails=None, threshold=None, params=None, decimal_limit=4):
        self.func = func
        self.lb, self.ub = np.array(lb, float), np.array(ub, float)
        self.targets = np.array(targets, float)
        self.threshold = None if threshold is None else np.array(threshold)
        self.constraint = constraint or (lambda x: True)
        self.fails = fails or (lambda n, x: False)   # fails(call number, x) -> True to fail
        self.calls = []       # (x, succeeded) for every objective function call
        self.best = np.inf    # best distance from the targets over the successful calls
        self.best_x = None
        p = make_params(len(lb))
        if BOUNDARIES != [None]:
            p['BOUNDARY'] = BOUNDARIES[0] if boundary is None else boundary
        p.update(params or {})
        self.seed = seed
        np.random.seed(seed)                        # for any use of the global numpy generator
        with seeded(seed):
            self.opt = Optimizer([list(lb)], [list(ub)], list(targets), tol, maxit,
                                 self.objective, lambda X: bool(self.constraint(self.flat(X))),
                                 pd.DataFrame({k: [v] for k, v in p.items()}),
                                 parent=None,
                                 evaluate_threshold=threshold is not None,
                                 obj_threshold=threshold,
                                 decimal_limit=decimal_limit)
        self.global_state = np.random.get_state()   # so that runs do not share the global generator

    @staticmethod
    def flat(X):
        return np.array(X, dtype=float).ravel()

    def distance(self, outputs):
        """Distance from the targets, by the rules in the README (target or threshold)."""
        out = np.array(outputs, float).ravel()
        d = np.abs(self.targets - out)
        if self.threshold is not None:
            eps = np.finfo(float).eps
            d = np.where((self.threshold == 1) & (out <= self.targets), eps, d)
            d = np.where((self.threshold == 2) & (out >= self.targets), eps, d)
        return float(np.linalg.norm(d))

    def objective(self, X, NO_OF_OUTS=1):
        x = self.flat(X)
        if self.fails(len(self.calls), x):
            self.calls.append((x.copy(), False))
            return [0.0] * len(self.targets), False
        self.calls.append((x.copy(), True))
        out = self.func(x)
        d = self.distance(out)
        if d < self.best:
            self.best, self.best_x = d, x.copy()
        return list(out), True

    def loop(self, passes=None, allow_update=True):
        """The control loop from the README. Fails the test if the run hangs."""
        idle = done = 0
        np.random.set_state(self.global_state)
        with seeded(self.seed):                     # for generators made during the run
            while not self.opt.complete() and (passes is None or done < passes):
                n = len(self.calls)
                self.opt.step(True)
                self.opt.call_objective(allow_update)
                done += 1
                idle = 0 if len(self.calls) != n else idle + 1
                assert idle < MAX_PASSES, \
                    f'HANG: {MAX_PASSES} passes without an evaluation, iter={self.iter}, complete() never True'
        self.global_state = np.random.get_state()
        return self

    @property
    def iter(self):
        return int(self.opt.get_convergence_data()[0])

    @property
    def reported(self):
        return float(self.opt.get_convergence_data()[1])

    @property
    def solution(self):
        return self.flat(self.opt.get_optimized_soln())

    @property
    def points(self):
        return np.array([x for x, ok in self.calls])

    def check_result(self):
        """The reported best is the best evaluated location, with its own score."""
        assert self.best_x is not None, 'no successful evaluation in this run'
        assert self.reported == pytest.approx(self.best, rel=1e-9, abs=1e-12), \
            f'reported best {self.reported:.6g}, best evaluated {self.best:.6g}'
        sol = self.solution
        assert any(ok and np.allclose(x, sol, rtol=0, atol=1e-12) for x, ok in self.calls), \
            f'the reported solution {sol} was never evaluated'
        assert self.distance(self.func(sol)) == pytest.approx(self.reported, rel=1e-9, abs=1e-12), \
            'the reported solution does not give the reported score'
        assert self.constraint(sol), 'the reported solution does not meet the constraints'


def identical(a, b):
    """Two runs evaluated the same locations and report the same result."""
    assert a.iter == b.iter
    assert np.array_equal(a.points, b.points), 'the two runs evaluated different locations'
    assert np.array_equal(a.solution, b.solution)
    assert a.reported == b.reported


# ------------------------------------------------------------ the run ends
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_run_ends_and_reports_the_best_evaluated_point(boundary, seed):
    r = Run(boundary=boundary, seed=seed).loop()
    assert r.opt.complete()
    r.check_result()


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_three_inputs_two_outputs(boundary, seed):
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0, 0), boundary=boundary, seed=seed).loop()
    r.check_result()


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_minimum_in_a_corner(boundary, seed):
    # agents overshoot the bounds often, which exercises the boundary handling
    r = Run(sphere(4.9, 4.9), boundary=boundary, seed=seed, maxit=2 * MAXIT).loop()
    r.check_result()


@pytest.mark.skipif(INVISIBLE is None, reason='this optimizer has no invisible boundary')
def test_invisible_boundary_ends_when_every_agent_has_left():
    # forced, so that the result does not depend on the seed
    r = Run(boundary=INVISIBLE).loop(passes=50)
    r.opt.Active[:] = 0
    r.loop()
    assert r.opt.complete()
    assert r.iter < r.opt.maxit, 'the run should end early, not reach maxit'


def test_stops_at_maxit():
    limit = MAXIT // 2 + 7
    r = Run(maxit=limit).loop()
    assert r.iter <= limit + MAXIT_OVERSHOOT, f'maxit={limit}, but the run ended at iter={r.iter}'
    if not ENDS_EARLY:
        assert r.iter >= limit, f'the run ended at iter={r.iter}, before maxit={limit}'
    assert len(r.calls) == r.iter


def test_stops_when_converged():
    # every location is a perfect result, so the first evaluations converge
    r = Run(lambda x: [0.0], tol=1e-6, maxit=MAXIT).loop()
    assert r.reported < 1e-6
    assert r.iter < MAXIT, 'the run did not stop when the tolerance was met'


def test_maxit_of_one():
    r = Run(maxit=1).loop()
    assert 1 <= len(r.calls) <= 1 + MAXIT_OVERSHOOT
    r.check_result()


# ------------------------------------------------------------- counting
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_iter_is_the_number_of_objective_calls(boundary):
    r = Run(boundary=boundary)
    for _ in range(40):
        r.loop(passes=5)
        assert r.iter == len(r.calls), f'iter={r.iter} after {len(r.calls)} objective function calls'


# ------------------------------------------------- bounds and constraints
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_never_evaluates_outside_the_bounds(boundary, seed):
    r = Run(sphere(4.9, -4.9), boundary=boundary, seed=seed, maxit=2 * MAXIT).loop()
    low = (r.points < r.lb - 1e-12).any(axis=1)
    high = (r.points > r.ub + 1e-12).any(axis=1)
    assert not (low | high).any(), f'{int((low | high).sum())} of {len(r.points)} evaluations were out of bounds'


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_never_evaluates_outside_the_constraints(boundary, seed):
    feasible = lambda x: x[0] + x[1] < 1          # noqa: E731
    r = Run(boundary=boundary, seed=seed, constraint=feasible).loop()
    bad = [x for x, ok in r.calls if not feasible(x)]
    assert not bad, f'{len(bad)} of {len(r.calls)} evaluations broke the constraint'
    r.check_result()


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_small_feasible_region_does_not_hang(boundary):
    # 16% of the search space is feasible, and it is not near the diagonal
    r = Run(sphere(3, -2), boundary=boundary, constraint=lambda x: x[0] > 1 and x[1] < -1).loop()
    r.check_result()


@needs_boundary
@pytest.mark.parametrize('boundary', [b for b in BOUNDARIES if b in (2, 3)])
def test_boundary_does_not_send_agents_to_the_upper_corner(boundary):
    r = Run(boundary=boundary).loop()
    corner = int((r.points == r.ub).all(axis=1).sum())
    assert corner <= 0.05 * len(r.points), f'{corner} of {len(r.points)} evaluations were exactly at the upper bounds'


def test_range_finer_than_decimal_limit():
    r = Run(sphere(1.5e-4, 1.5e-4), (1.1e-4, 1.1e-4), (1.9e-4, 1.9e-4), maxit=MAXIT // 4,
            params=FINE_RANGE_PARAMS).loop()
    out = ((r.points < 1.1e-4 - 1e-12) | (r.points > 1.9e-4 + 1e-12)).any(axis=1)
    assert not out.any(), f'{int(out.sum())} of {len(r.points)} evaluations were out of bounds'


# ------------------------------------------------------ failed evaluations
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_failed_evaluations_count_and_are_never_scored(boundary, seed):
    coin = np.random.default_rng(seed + 99)
    r = Run(boundary=boundary, seed=seed, fails=lambda n, x: coin.random() < 0.3).loop()
    assert any(not ok for x, ok in r.calls), 'the test did not produce failures'
    assert r.iter == len(r.calls), 'a failed evaluation has to count as an iteration'
    r.check_result()
    if PERSONAL_BESTS:
        # no agent may hold a personal best that belongs to another location
        places, scores = (np.array(getattr(r.opt, name)) for name in PERSONAL_BESTS)
        for p, f in zip(places, scores):
            score = float(np.linalg.norm(f))
            if score < 1e15:
                assert r.distance(r.func(r.flat(p))) == pytest.approx(score, rel=1e-6, abs=1e-9), \
                    f'a personal best at {r.flat(p)} is stored with the score of another location'


def test_first_evaluation_fails():
    r = Run(fails=lambda n, x: n == 0).loop()
    assert r.iter == len(r.calls)
    r.check_result()


def test_a_location_that_always_fails_does_not_stop_the_run():
    first = []

    def fails(n, x):
        if not first:
            first.append(x.copy())
        return np.allclose(x, first[0])

    r = Run(fails=fails).loop()
    assert len(r.calls) > MAXIT // 6
    r.check_result()


def test_every_evaluation_fails():
    limit = MAXIT // 4
    r = Run(fails=lambda n, x: True, maxit=limit).loop()
    assert r.iter <= limit + MAXIT_OVERSHOOT
    assert ENDS_EARLY or r.iter >= limit
    assert r.best_x is None
    assert r.reported > 1e6, f'no evaluation succeeded, but a best of {r.reported} is reported'


# ---------------------------------------------------- pause, export, import
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_same_seed_gives_the_same_run(boundary):
    identical(Run(boundary=boundary, seed=3).loop(), Run(boundary=boundary, seed=3).loop())


@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_allow_update_false_changes_nothing(boundary):
    limit = (2 * MAXIT) // 3
    plain = Run(boundary=boundary, seed=5, maxit=limit).loop()
    paused = Run(boundary=boundary, seed=5, maxit=limit)
    while not paused.opt.complete():
        paused.loop(passes=7)
        n = len(paused.calls)
        # the controller holds the optimizer. The first held pass still finishes the
        # move that the last evaluation allowed; after that nothing may change
        paused.loop(passes=1, allow_update=False)
        before = (paused.iter, paused.reported, paused.solution.copy())
        paused.loop(passes=3, allow_update=False)
        after = (paused.iter, paused.reported, paused.solution.copy())
        assert before[0] == after[0], 'iter changed while allow_update was False'
        assert before[1] == after[1] and np.array_equal(before[2], after[2]), 'the best changed while paused'
        held = paused.points[n:]
        assert len(held) == 0 or (held == held[0]).all(), 'the location changed while allow_update was False'
        del paused.calls[n:]                              # those calls were not part of the run
    identical(plain, paused)


@needs_export
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_export_then_import_continues_the_same_run(boundary):
    limit = (4 * MAXIT) // 5
    plain = Run(boundary=boundary, seed=7, maxit=limit).loop()
    first = Run(boundary=boundary, seed=7, maxit=limit).loop(passes=limit // 3)
    state = copy.deepcopy(getattr(first.opt, EXPORT)())
    second = Run(boundary=boundary, seed=11, maxit=limit)
    if IMPORT_TAKES_OBJECTIVE:
        getattr(second.opt, IMPORT)(state, second.objective)
    else:
        getattr(second.opt, IMPORT)(state)
    if hasattr(first.opt, 'rng'):
        second.opt.rng = first.opt.rng      # the random generator is not part of the export
    second.calls = list(first.calls)
    second.best, second.best_x = first.best, first.best_x
    second.seed, second.global_state = first.seed, first.global_state
    second.loop()
    identical(plain, second)
    second.check_result()


# ------------------------------------------------------------- edge sizes
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_one_input(boundary):
    Run(sphere(1.2345), (-5,), (5,), boundary=boundary).loop().check_result()


@pytest.mark.skipif(SMALLEST_POPULATION is None, reason='this optimizer has no population')
@pytest.mark.parametrize('boundary', BOUNDARIES)
def test_smallest_population(boundary):
    Run(boundary=boundary, params=SMALLEST_POPULATION, maxit=MAXIT // 3).loop().check_result()


@pytest.mark.parametrize('threshold', [(0, 0), (1, 1), (2, 2), (0, 1), (2, 0)])
def test_threshold_modes(threshold):
    # 0 = equal to the target, 1 = less than or equal, 2 = greater than or equal
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0.05, 0.4), threshold=list(threshold)).loop()
    r.check_result()


def test_threshold_of_the_wrong_length_falls_back_to_targets():
    r = Run(two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0, 0), threshold=[1], maxit=MAXIT // 3)
    r.threshold = None          # the optimizer is expected to ignore it
    r.loop().check_result()


# ------------------------------------------------------------- numerics
def test_underflow_in_the_objective_does_not_crash():
    f = lambda x: [float(1 - np.exp(-1000 * np.float64(x[0]**2 + x[1]**2)))]   # noqa: E731
    Run(f, maxit=MAXIT // 4).loop().check_result()


@pytest.mark.parametrize('scale', [1e-8, 1e8])
def test_objective_scale_does_not_crash(scale):
    Run(lambda x: [scale * himmelblau(x)[0]]).loop().check_result()


def test_optimizer_does_not_change_numpy_error_settings():
    before = np.geterr()
    Run(maxit=MAXIT // 10).loop()
    assert np.geterr() == before, 'the optimizer changed np.seterr() for the whole program'


# ------------------------------------------------------------- examples
@pytest.mark.timeout(900)
@pytest.mark.parametrize('script', EXAMPLES)
def test_example_script_runs(script):
    done = subprocess.run([sys.executable, script], cwd=SRC, capture_output=True, text=True, timeout=840)
    assert done.returncode == 0, done.stderr[-2000:]

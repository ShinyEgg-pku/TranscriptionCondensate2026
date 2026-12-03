import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
from numba import njit


PRESETS = {
    "main": dict(n_genes=400, D_m2_s=1e-15, R_m=1.24e-6,
                 a0_m=7.5e-9, v0_m3=1.77e-24, k_load_s_inv=1.0,
                 tau_e_s=40.0),
    "supplement": dict(n_genes=400, D_m2_s=2e-16, R_m=1.24e-6,
                       a0_m=7.5e-9, v0_m3=1.77e-24, k_load_s_inv=0.1,
                       tau_e_s=90.0),
}
PARAMETERS = PRESETS["main"]


@njit(inline='always')
def _add(tree, i, delta):
    i += 1
    while i < len(tree):
        tree[i] += delta
        i += i & -i


@njit(inline='always')
def _find(tree, w, highest_bit):
    i = 0
    bit = highest_bit
    while bit:
        j = i + bit
        if j < len(tree) and tree[j] <= w:
            i = j
            w -= tree[j]
        bit >>= 1
    return min(i, len(tree)-2)


@njit(cache=True, nogil=True)
def _reactions(draws, logdraw, kinetic, states, trees, state, rates,
               end_time, highest_bit, times, codes, genes):
    time, free, capture_sum, elongating, waiting, initiated = state
    loading_rate, init_rate, term_rate = rates
    condensed, promoter, elongation = states
    capture_tree, waiting_tree, init_tree, term_tree = trees
    length = 0
    for i in range(len(draws)):
        if time >= end_time:
            break
        capture_end = free*capture_sum
        loading_end = capture_end + loading_rate*waiting
        init_end = loading_end + init_rate*initiated
        total = init_end + term_rate*elongating
        if total <= 0.0:
            raise ValueError('Unexpected exhausted reaction pool')
        time += -logdraw[i]/total
        choice = draws[i,1]*total
        target = draws[i,2]
        if choice < capture_end:
            g = _find(capture_tree, target*capture_sum, highest_bit)
            before = condensed[g] + promoter[g]
            condensed[g] += 1
            free -= 1.0
            delta = kinetic[before+1] - kinetic[before]
            _add(capture_tree,g,delta)
            capture_sum += delta
            if condensed[g] == 1 and promoter[g] == 0:
                waiting += 1
                _add(waiting_tree,g,1.0)
            code = 0
        elif choice < loading_end:
            g = _find(waiting_tree, target*waiting, highest_bit)
            condensed[g] -= 1
            promoter[g] = 1
            waiting -= 1
            _add(waiting_tree,g,-1.0)
            initiated += 1
            _add(init_tree,g,1.0)
            continue
        elif choice < init_end:
            g = _find(init_tree, target*initiated, highest_bit)
            promoter[g] = 0
            elongation[g] += 1
            elongating += 1.0
            _add(term_tree,g,1.0)
            initiated -= 1
            _add(init_tree,g,-1.0)
            delta = kinetic[condensed[g]] - kinetic[condensed[g]+1]
            _add(capture_tree,g,delta)
            capture_sum += delta
            if condensed[g] >= 1:
                waiting += 1
                _add(waiting_tree,g,1.0)
            code = 1
        else:
            g = _find(term_tree, target*elongating, highest_bit)
            elongation[g] -= 1
            elongating -= 1.0
            _add(term_tree,g,-1.0)
            free += 1.0
            code = 2
        times[length] = time
        codes[length] = code
        genes[length] = g
        length += 1
    state[0] = time
    state[1] = free
    state[2] = capture_sum
    state[3] = elongating
    state[4] = waiting
    state[5] = initiated
    return length


def run_events(nt, km, seed, end, *, parameters=None):

    if parameters is None:
        parameters = dict(D=1e-15,R=1.24e-6,v0=1.77e-24,a0=7.5*1e-9,
                          k_load=1.0,tau_e=40.,num_clusters=400)
    p = parameters
    n = int(p['num_clusters'])
    kinetic = ((3.0*p['D']/p['R']**3) * np.cbrt(
              3.0*np.arange(20001)*p['v0']/(4.0*np.pi)+p['a0']**3))
    rng = np.random.RandomState()
    key = random.Random(int(seed)).getstate()[1]
    rng.set_state(('MT19937',np.asarray(key[:-1],dtype=np.uint32),key[-1],0,0.0))
    unit0 = random.Random(int(seed)).random()
    preflight = rng.get_state()
    assert rng.random_sample() == unit0
    rng.set_state(preflight)
    trees = np.zeros((4,n+1), dtype=np.float64)
    for gene in range(n):
        index = gene + 1
        while index <= n:
            trees[0,index] += kinetic[0]
            index += index & -index
    states = np.zeros((3,n),dtype=np.int64)
    state = np.array([0.,nt,kinetic[0]*n,0.,0.,0.])
    rates = np.array([p['k_load'],km,(1.e-6/p['tau_e'])/1.e-6])
    top_bit = 1 << (n.bit_length()-1)
    pieces = []
    batch = 131072
    while state[0] < end:
        draws = rng.random_sample((batch,3))
        logdraw = np.fromiter(map(math.log,draws[:,0]), dtype=np.float64, count=batch)
        arrays = (np.empty(batch,dtype=np.float64),np.empty(batch,dtype=np.int8),
                  np.empty(batch,dtype=np.int32))
        length = _reactions(draws,logdraw,kinetic,states,trees,state,rates,
                            end,top_bit,*arrays)
        pieces.append(tuple(arr[:length].copy() for arr in arrays))
    return tuple(np.concatenate(col) for col in zip(*pieces))


@njit(nogil=True)
def _batch(draws, kinetic, states, trees, active, rates, top_bit,
           edges, cursor, minima, totals, counts_at_end, snapshots, free_at_end,
           last_record_time, last_record_at_end, threshold, first_hit, hit_at_end):
    t, free, capture_sum, elongating, waiting, initiated = active
    nd, ni, ne = states
    cap_tree, wait_tree, ini_tree, term_tree = trees
    load, init, term = rates
    for i in range(len(draws)):
        ca = free * capture_sum
        lo = ca + load * waiting
        inn = lo + init * initiated
        total = inn + term * elongating
        if total <= 0.0:
            raise ValueError("No reactions available")
        event_time = t - math.log(draws[i, 0]) / total


        while cursor < len(edges) and edges[cursor] < event_time:
            w = cursor // 2
            if cursor % 2 == 0:
                minima[w] = nd + ni
            else:
                counts_at_end[w] = totals
                snapshots[w] = states
                free_at_end[w] = int(free)
                last_record_at_end[w] = last_record_time
                hit_at_end[w] = first_hit
            cursor += 1
        if cursor == len(edges):
            break
        t = event_time
        choice = draws[i, 1] * total
        target = draws[i, 2]
        if choice < ca:
            g = _find(cap_tree, target * capture_sum, top_bit)
            q = nd[g] + ni[g]
            nd[g] += 1
            free -= 1.0
            delta = kinetic[q + 1] - kinetic[q]
            _add(cap_tree, g, delta)
            capture_sum += delta
            if nd[g] == 1 and ni[g] == 0:
                waiting += 1.0
                _add(wait_tree, g, 1.0)
            if math.isnan(first_hit) and threshold > 0 and q + 1 >= threshold:
                first_hit = t
            totals[0] += 1
        elif choice < lo:
            g = _find(wait_tree, target * waiting, top_bit)
            nd[g] -= 1
            ni[g] = 1
            waiting -= 1.0
            _add(wait_tree, g, -1.0)
            initiated += 1.0
            _add(ini_tree, g, 1.0)
            continue
        elif choice < inn:
            g = _find(ini_tree, target * initiated, top_bit)
            ni[g] = 0
            ne[g] += 1
            elongating += 1.0
            _add(term_tree, g, 1.0)
            initiated -= 1.0
            _add(ini_tree, g, -1.0)
            delta = kinetic[nd[g]] - kinetic[nd[g] + 1]
            _add(cap_tree, g, delta)
            capture_sum += delta
            if nd[g] >= 1:
                waiting += 1.0
                _add(wait_tree, g, 1.0)
            if cursor % 2 == 1:
                w = cursor // 2
                if nd[g] < minima[w, g]:
                    minima[w, g] = nd[g]
            totals[1] += 1
        else:
            g = _find(term_tree, target * elongating, top_bit)
            ne[g] -= 1
            elongating -= 1.0
            _add(term_tree, g, -1.0)
            free += 1.0
            totals[2] += 1
        last_record_time = t
    active[:] = (t, free, capture_sum, elongating, waiting, initiated)
    return cursor, last_record_time, first_hit


def run(nt, k_ini, seed, endpoints=(1e7, 2e7, 5e7), *, window_s=10_000.,
        initial=None, threshold_q=None, parameters=None):


    p = PARAMETERS if parameters is None else parameters
    n = int(p["n_genes"])
    end = np.asarray(endpoints, dtype=np.float64)
    if (end.ndim != 1 or len(end) == 0 or not np.isfinite(end).all() or
            not (0 < window_s <= end[0]) or np.any(np.diff(end) < window_s)):
        raise ValueError("Expected finite, ordered, nonoverlapping windows")
    edges = np.column_stack((end - window_s, end)).ravel()
    if not (int(nt) == nt and nt > 0 and 0 < k_ini < np.inf):
        raise ValueError("Invalid nt or k_ini")
    if threshold_q is not None and not (int(threshold_q) == threshold_q and threshold_q >= 1):
        raise ValueError("Expected a positive integer threshold or None")
    nt = int(nt)
    states = np.zeros((3, n), dtype=np.int64)
    free = nt
    if initial is not None:
        free, *given = initial
        given = np.asarray(given)
        if given.shape != states.shape or not np.issubdtype(given.dtype, np.integer):
            raise ValueError("Expected integer Nd, Ni, Ne arrays with one entry per gene")
        states[:] = given
        if (int(free) != free or free < 0 or states.min() < 0 or states[1].max() > 1 or
                free + states.sum() != nt):
            raise ValueError("Inconsistent initial particle counts")
    nd, ni, ne = states
    q = nd + ni
    kinetic = (3 * p["D_m2_s"] / p["R_m"]**3) * np.cbrt(
        3 * np.arange(nt + 1) * p["v0_m3"] / (4 * np.pi) + p["a0_m"]**3)
    trees = np.zeros((4, n + 1))
    for g in range(n):
        j = g + 1
        values = (kinetic[q[g]], int(nd[g] > 0 and ni[g] == 0), ni[g], ne[g])
        while j <= n:
            for c, v in enumerate(values):
                trees[c, j] += v
            j += j & -j

    cap = kinetic[0] * n + np.sum(kinetic[q] - kinetic[0])
    active = np.array([0., free, cap, ne.sum(), ((nd > 0) & (ni == 0)).sum(), ni.sum()])
    rates = np.array([p["k_load_s_inv"], k_ini, (1e-6 / p["tau_e_s"]) / 1e-6])
    totals = np.zeros(3, dtype=np.int64)
    counts = np.zeros((len(end), 3), dtype=np.int64)
    minima = np.empty((len(end), n), dtype=np.int64)
    snaps = np.empty((len(end), 3, n), dtype=np.int64)
    free_at = np.zeros(len(end), dtype=np.int64)
    times_at = np.full(len(end), np.nan)
    hits_at = np.full(len(end), np.nan)
    threshold = 0 if threshold_q is None else int(threshold_q)
    first_hit = 0. if threshold and np.any(q >= threshold) else np.nan
    last_record_time = np.nan
    bits = 1 << (n.bit_length()-1)
    rng = np.random.RandomState()
    key = random.Random(int(seed)).getstate()[1]
    rng.set_state(("MT19937", np.asarray(key[:-1], dtype=np.uint32), key[-1], 0, 0.0))
    cursor = 0
    while cursor < len(edges):
        draws = rng.random_sample((131_072, 3))
        cursor, last_record_time, first_hit = _batch(
            draws, kinetic, states, trees, active, rates, bits, edges, cursor,
            minima, totals, counts, snaps, free_at, last_record_time, times_at,
            threshold, first_hit, hits_at)
    if (np.any(free_at + snaps.sum(axis=(1, 2)) != nt) or np.min(snaps) < 0 or
            np.max(snaps[:, 1]) > 1 or np.min(minima) < 0 or np.min(free_at) < 0):
        raise RuntimeError("Endpoint conservation or nonnegativity check failed")
    return dict(endpoints=end, min_q=minima, event_counts=counts, final_states=snaps,
                free=free_at, last_record_time=times_at, first_hit=hits_at)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Four-channel Gillespie simulation from an all-free Pol II state.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=("Physical parameters use SI units: D in m^2/s; R and a0 in m; "
                "v0 in m^3; k_load and k_ini in s^-1; tau_e and times in s. "
                "The phase criterion is a fixed gene's Q=Nd+Ni strictly greater "
                "than 10 throughout the final window. A phase-grid point requires "
                "at least 3 passing trajectories among 5 independently specified seeds. "
                "This program runs one seed only. Requires NumPy and Numba."))
    parser.add_argument("--preset", choices=tuple(PRESETS), default="main",
                        help="main: Fig. 2 parameters; supplement: Fig. S2 parameters")
    parser.add_argument("--nt", type=int, default=130, help="total number of Pol II particles")
    parser.add_argument("--k-ini", type=float, default=1 / 175,
                        help="initiation rate in s^-1; specify the desired sampling point")
    parser.add_argument("--seed", type=int, default=7001, help="random seed")
    parser.add_argument("--end", type=float, default=1e6,
                        help="simulation endpoint in s; formal phase scans use 2e8")
    parser.add_argument("--window", type=float, default=10000.0,
                        help="duration in s of the final continuous observation window")
    parser.add_argument("--mode", choices=("window", "events"), default="window",
                        help=("window: endpoint states and exact window minima; events: "
                              "also retain the original full capture/initiation/termination "
                              "event stream (loading remains unrecorded) and replay once "
                              "for exact endpoint states; requires more memory and time"))
    parser.add_argument("--output", type=Path, default=Path("Gillespie_result.npz"),
                        help="NPZ output path; existing files are never overwritten")
    args = parser.parse_args(argv)
    if args.nt <= 0 or not math.isfinite(args.k_ini) or args.k_ini <= 0:
        parser.error("--nt and --k-ini must be positive")
    if (not math.isfinite(args.end) or not math.isfinite(args.window)
            or not 0 < args.window <= args.end):
        parser.error("expected 0 < --window <= --end with finite times")
    if not -(2 ** 63) <= args.seed < 2 ** 63:
        parser.error("--seed must fit a signed 64-bit integer")
    if args.mode == "events" and args.nt > 20000:
        parser.error("the archived event recorder supports --nt <= 20000")
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".npz":
        parser.error("--output must end with .npz")
    if output.exists():
        parser.error(f"output already exists: {output}")
    if not output.parent.is_dir():
        parser.error(f"output directory does not exist: {output.parent}")
    parameters = PRESETS[args.preset].copy()
    if args.preset == "main" and args.mode == "events":
        parameters["a0_m"] = 7.5 * 1e-9
    result = run(args.nt, args.k_ini, args.seed, endpoints=(args.end,),
                 window_s=args.window, threshold_q=11, parameters=parameters)
    persistent_genes = np.flatnonzero(result["min_q"][0] > 10)
    metadata = dict(
        preset=args.preset, mode=args.mode, nt=args.nt, k_ini_s_inv=args.k_ini,
        seed=args.seed, end_s=args.end, window_s=args.window,
        window_start_s=args.end - args.window, parameters=parameters,
        initial_condition="all Pol II free; Nd=Ni=Ne=0 for all genes",
        state_axes="endpoint, state (Nd, Ni, Ne), zero-based gene index",
        event_count_columns="cumulative capture, initiation, termination at endpoint",
        phase_criterion="at least one fixed gene has Q=Nd+Ni > 10 throughout the window",
        classification_scope="one trajectory; no five-seed majority vote performed",
        event_code_mapping={"0": "capture", "1": "initiation", "2": "termination"},
        loading_events_recorded=False,
        event_interval=("raw archived stream may include its final event after end; "
                        "use event_in_requested_interval for times <= end"),
        a0_representation=("main events preserves the archived 7.5 * 1e-9 expression; "
                           "main window and supplement preserve the 7.5e-9 literal"))
    result.update(
        parameters_json=np.array(json.dumps(parameters, sort_keys=True)),
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
        seed=np.array(args.seed, dtype=np.int64),
        nt=np.array(args.nt, dtype=np.int64),
        k_ini_s_inv=np.array(args.k_ini),
        window_s=np.array(args.window),
        window_start_s=np.array(args.end - args.window),
        persistent_gene_indices=persistent_genes,
        passed=np.array(len(persistent_genes) > 0),
        best_gene_min_q=np.array(np.max(result["min_q"][0])))
    if args.mode == "events":
        event_parameters = dict(D=parameters["D_m2_s"], R=parameters["R_m"],
                                v0=parameters["v0_m3"], a0=parameters["a0_m"],
                                k_load=parameters["k_load_s_inv"],
                                tau_e=parameters["tau_e_s"],
                                num_clusters=parameters["n_genes"])
        times, codes, genes = run_events(args.nt, args.k_ini, args.seed, args.end,
                                         parameters=event_parameters)
        result.update(times=times, codes=codes, genes=genes,
                      event_in_requested_interval=times <= args.end)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **result)
    print(f"Saved {output}")
    print(f"Window: {args.end - args.window:g} to {args.end:g} s; "
          f"best fixed-gene minimum Q: {int(result['best_gene_min_q'])}; "
          f"Q > 10 throughout: {bool(result['passed'])}")


if __name__ == "__main__":
    main()

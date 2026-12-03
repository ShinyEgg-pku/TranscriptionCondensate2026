import argparse
import os
from pathlib import Path

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="OpenMM Brownian dynamics of chromatin and Pol II in a cubic box.")
    parser.add_argument("--system", choices=("single", "multi"), default="multi", help="single: 500 chromatin beads, 1 gene, 300 nm box; multi: 5000 beads, 10 genes, 600 nm box (default: multi)")
    parser.add_argument("--nt", type=int, default=None, help="Pol II copy number (default: 30 for single, 10 for multi)")
    parser.add_argument("--seed", type=int, default=2, help="Python and NumPy random seed (default: 2); OpenMM retains its original automatic seed")
    parser.add_argument("--output", type=Path, default=None, help="new output directory; must not already exist (default: MD_<system>_Nt<nt>_seed<seed>)")
    parser.add_argument("--platform", choices=("CUDA", "CPU", "Reference"), default="CUDA", help="OpenMM platform (default: CUDA with mixed precision)")
    args = parser.parse_args(argv)
    if args.nt is None:
        args.nt = 30 if args.system == "single" else 10
    if args.nt <= 0:
        parser.error("--nt must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if args.output is None:
        args.output = Path(f"MD_{args.system}_Nt{args.nt}_seed{args.seed}")
    args.output = args.output.expanduser().resolve()
    return args

def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}. Select a new --output directory.")
    import math
    import random
    import numpy as np
    from openmm.unit import nanometer, picosecond
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(args.output)
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)

    OUTPUT_FILENAME = "init_config.pdb"
    BOX_SIZE_NM = 300.0 if args.system == "single" else 600
    CHROM_DIAM_NM     = 10.0
    POL2_DIAM_NM      = 15.0
    BOND_LENGTH_NM    = CHROM_DIAM_NM

    N_CHROM_BEADS = 500 if args.system == "single" else 5000
    N_POL2 = args.nt

    N_GENES = 1 if args.system == "single" else 10
    GENE_LEN = 100

    GENE_REGIONS = {}
    PROMOTER_IDXS = set()
    occupied_beads = set()
    gene_count = 0

    print(f"Generating {N_GENES} non-overlapping gene regions "
          f"(each {GENE_LEN} beads) with random orientations...")
    while gene_count < N_GENES:
        start_idx = random.randint(0, N_CHROM_BEADS - GENE_LEN)
        end_idx = start_idx + GENE_LEN - 1
        if not any(i in occupied_beads for i in range(start_idx, end_idx + 1)):
            gene_name = f"GENE{gene_count + 1}"
            GENE_REGIONS[gene_name] = (start_idx, end_idx)
            is_forward = random.choice([True, False])
            if is_forward:
                PROMOTER_IDXS.add(start_idx)
            else:
                PROMOTER_IDXS.add(end_idx)
            for i in range(start_idx, end_idx + 1):
                occupied_beads.add(i)
            gene_count += 1

    RESIDUE_NAMES = {
        "promoter": "PRO",
        "gene":     "GEN",
        "chromatin":"CHR",
        "pol2":     "POL"
    }

    class Atom:
        def __init__(self, serial, name, res_name, chain_id, res_seq, x, y, z):
            self.serial   = serial
            self.name     = name
            self.res_name = res_name
            self.chain_id = chain_id
            self.res_seq  = res_seq
            self.x = x; self.y = y; self.z = z

    def normalize(v):
        norm = np.linalg.norm(v)
        return v if norm == 0 else v / norm

    BOX_SIZE_ANG  = BOX_SIZE_NM * 10.0
    BOND_LENGTH_ANG = BOND_LENGTH_NM * 10.0

    print(f"Generating random-walk chain (N={N_CHROM_BEADS}) in {BOX_SIZE_NM} nm box...")
    initial_coords = []
    curr_pos = np.array([BOX_SIZE_ANG/2.0]*3)
    initial_coords.append(curr_pos)

    for i in range(1, N_CHROM_BEADS):
        valid = False
        while not valid:
            rand_vec = normalize(np.random.uniform(-1, 1, 3))
            next_pos = initial_coords[-1] + rand_vec * BOND_LENGTH_ANG
            margin = 50.0
            if (margin < next_pos[0] < BOX_SIZE_ANG - margin and
                margin < next_pos[1] < BOX_SIZE_ANG - margin and
                margin < next_pos[2] < BOX_SIZE_ANG - margin):
                initial_coords.append(next_pos)
                valid = True

    for i in range(N_POL2):
        pos = np.random.uniform(50.0, BOX_SIZE_ANG - 50.0, 3)
        initial_coords.append(pos)

    initial_positions_angstrom = np.array(initial_coords)

    def write_config_pdb(coords_angstrom):

        atoms = []
        serial = 1

        for i in range(N_CHROM_BEADS):
            res_name = RESIDUE_NAMES["chromatin"]
            for start, end in GENE_REGIONS.values():
                if start <= i <= end:
                    res_name = RESIDUE_NAMES["gene"]
                    break
            if i in PROMOTER_IDXS:
                res_name = RESIDUE_NAMES["promoter"]
            x, y, z = coords_angstrom[i]
            atoms.append(Atom(serial, "CA", res_name, "A", (i % 9999) + 1, x, y, z))
            serial += 1

        for i in range(N_POL2):
            x, y, z = coords_angstrom[N_CHROM_BEADS + i]
            atoms.append(Atom(serial, "C", RESIDUE_NAMES["pol2"], "B", (i % 9999) + 1, x, y, z))
            serial += 1

        with open(OUTPUT_FILENAME, 'w') as f:
            f.write(f"CRYST1{BOX_SIZE_ANG:9.3f}{BOX_SIZE_ANG:9.3f}{BOX_SIZE_ANG:9.3f}"
                    f"  90.00  90.00  90.00 P 1           1\n")
            for a in atoms:
                f.write(f"ATOM  {a.serial:5d} {a.name:^4s} {a.res_name:3s} "
                        f"{a.chain_id:1s}{a.res_seq:4d}    "
                        f"{a.x:8.3f}{a.y:8.3f}{a.z:8.3f}  1.00  0.00\n")
            for i in range(1, N_CHROM_BEADS):
                f.write(f"CONECT{i:5d}{i+1:5d}\n")
            f.write("END\n")

    write_config_pdb(initial_positions_angstrom)

    import sys, time
    import openmm as mm
    import openmm.app as app
    from openmm.app import DCDReporter, StateDataReporter
    import mdtraj as md

    start_time_wall = time.time()

    sigma_chrom = 2/3
    sigma_pol2  = 1.0

    kBT   = 1.0
    D_ref = 1.0

    K_BOND  = 20.0
    K_TRANS = 30.0
    K_WALL  = 100.0
    EPS_POL2 = 3.5

    r0_bond = sigma_chrom
    r0_bind = 0.5 * (sigma_chrom + sigma_pol2)

    dt_star = 0.0002
    EQUILIBRATION_STEPS = 10_000_000

    steps_per_bead  = 8888
    mean_prom_steps = 3888888

    capture_radius  = 3.0 * sigma_chrom

    SIGMA_MAP = 1.0
    KBT_MAP   = 1.0
    TAU_MAP = SIGMA_MAP**2 / D_ref
    if args.system == "single":
        SEC_PER_TAU = 0.225

    COORD_SCALE = 15.0

    TEMPERATURE = KBT_MAP / 0.0083144621
    MASS_POL2   = 1.0
    MASS_CHROM  = 0.5
    D_MAP       = SIGMA_MAP**2 / TAU_MAP
    GAMMA_FRIC  = KBT_MAP / (MASS_POL2 * D_MAP)
    DT_PS       = dt_star * TAU_MAP

    box_L = BOX_SIZE_NM / COORD_SCALE

    input_file = OUTPUT_FILENAME
    print(f"Loading {input_file}...")
    input_coords = md.load(input_file)
    topology = input_coords.topology.to_openmm()
    nparticles = topology.getNumAtoms()

    n_chromatin = N_CHROM_BEADS
    assert nparticles > n_chromatin, "PDB particle count mismatch"
    n_pol2 = nparticles - n_chromatin

    pol2_indices      = list(range(n_chromatin, nparticles))
    chromatin_indices = list(range(n_chromatin))
    chrom_set = set(chromatin_indices)
    pol2_set  = set(pol2_indices)

    positions_nm = np.array(input_coords.xyz.tolist()[0][:nparticles])
    positions    = positions_nm / COORD_SCALE

    genes = []
    current_block = []
    for atom in input_coords.topology.atoms:
        if atom.index >= n_chromatin:
            break
        res_name = atom.residue.name
        if res_name in ('PRO', 'GEN'):
            current_block.append((atom.index, res_name))
        elif res_name == 'CHR' and current_block:
            s, e = current_block[0][0], current_block[-1][0]
            prom_idx = next((idx for idx, rn in current_block if rn == 'PRO'), None)
            if prom_idx is not None:
                genes.append({'promoter':prom_idx,
                              'terminator':e if prom_idx==s else s,
                              'direction':1 if prom_idx==s else -1})
            current_block = []

    if current_block:
        s, e = current_block[0][0], current_block[-1][0]
        prom_idx = next((idx for idx, rn in current_block if rn == 'PRO'), None)
        if prom_idx is not None:
            genes.append({'promoter':prom_idx,
                          'terminator':e if prom_idx==s else s,
                          'direction':1 if prom_idx==s else -1})

    promoter_indices = {g['promoter'] for g in genes}

    print(f"  Chromatin: 0-{n_chromatin-1}  |  Genes: {len(genes)}"
          f"  |  Free Pol II: {n_pol2}")
    for i, g in enumerate(genes):
        d = "Forward" if g['direction']==1 else "Reverse"
        print(f"    Gene {i+1} ({d}): Promoter({g['promoter']})"
              f" -> Terminator({g['terminator']})")

    system = mm.System()
    for i in range(nparticles):
        m = MASS_POL2 if i in pol2_set else MASS_CHROM
        system.addParticle(m)

    bond_k  = K_BOND * KBT_MAP / SIGMA_MAP**2
    bond_r0 = r0_bond * SIGMA_MAP
    BackboneForce = mm.CustomBondForce("0.5*k*(r-r0)^2")

    BackboneForce.addGlobalParameter('k', bond_k)
    BackboneForce.addGlobalParameter('r0', bond_r0)
    BackboneForce.setUsesPeriodicBoundaryConditions(False)
    for i in range(n_chromatin - 1):
        BackboneForce.addBond(i, i+1, [])
    system.addForce(BackboneForce)

    TranscriptionForce = mm.CustomBondForce("0.5*k_bind*(r-r0_bind)^2")
    TranscriptionForce.addPerBondParameter("k_bind")
    TranscriptionForce.addPerBondParameter("r0_bind")
    TranscriptionForce.setUsesPeriodicBoundaryConditions(False)

    k_trans_nm  = K_TRANS * KBT_MAP / SIGMA_MAP**2
    r0_bind_nm  = r0_bind * SIGMA_MAP

    transcription_beads = sorted({
        bead_idx
        for gene in genes
        for bead_idx in range(
            min(gene['promoter'], gene['terminator']),
            max(gene['promoter'], gene['terminator']) + 1
        )
    })

    bond_map = {}
    for pol_idx in pol2_indices:
        bond_map[pol_idx] = {}
        for bead_idx in transcription_beads:
            bid = TranscriptionForce.addBond(
                int(pol_idx), int(bead_idx), [0.0, r0_bind_nm])
            bond_map[pol_idx][bead_idx] = bid

    system.addForce(TranscriptionForce)

    K_REP = 100.0
    soft_expr = ("step(sig_eff-r) * (0.5*k_r*(r-sig_eff)^2); "
                 "sig_eff=0.5*(diam1+diam2)")
    SoftRep = mm.CustomNonbondedForce(soft_expr)
    SoftRep.addPerParticleParameter("diam")
    SoftRep.addGlobalParameter('k_r', K_REP * KBT_MAP / SIGMA_MAP**2)
    SoftRep.setCutoffDistance(1.6 * sigma_chrom * SIGMA_MAP)
    SoftRep.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)

    for i in range(nparticles):
        d = (sigma_pol2 if i in pol2_set else sigma_chrom) * SIGMA_MAP
        SoftRep.addParticle([d])

    SoftRep.addInteractionGroup(chrom_set, chrom_set)
    for i in range(n_chromatin - 1):
        SoftRep.addExclusion(i, i+1)
    system.addForce(SoftRep)

    EPS_WCA = 1.0
    wca_expr = ("4*eps_wca*((sig/r)^12 - (sig/r)^6) + eps_wca; "
                "sig=0.5*(d1+d2)")
    WCA = mm.CustomNonbondedForce(wca_expr)
    WCA.addPerParticleParameter("d")
    WCA.addGlobalParameter('eps_wca', EPS_WCA * KBT_MAP)
    WCA.setCutoffDistance(1.0)
    WCA.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)

    for i in range(nparticles):
        d = (sigma_pol2 if i in pol2_set else sigma_chrom) * SIGMA_MAP
        WCA.addParticle([d])

    WCA.addInteractionGroup(chrom_set, pol2_set)
    for i in range(n_chromatin - 1):
        WCA.addExclusion(i, i+1)
    system.addForce(WCA)

    lj_expr = ("4*eps_pair*((sig_pp/r)^12 - match*(sig_pp/r)^6); "
               "eps_pair=sqrt(eps1*eps2); "
               "match=step(1.5-state1)*step(1.5-state2)")
    LJ_Pol2 = mm.CustomNonbondedForce(lj_expr)
    LJ_Pol2.addPerParticleParameter("eps")
    LJ_Pol2.addPerParticleParameter("state")
    LJ_Pol2.addGlobalParameter('sig_pp', sigma_pol2 * SIGMA_MAP)
    LJ_Pol2.setCutoffDistance(6.0 * sigma_chrom * SIGMA_MAP)
    LJ_Pol2.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)

    eps_pol2_val = EPS_POL2 * KBT_MAP
    for i in range(nparticles):
        LJ_Pol2.addParticle([eps_pol2_val, 1.0] if i in pol2_set else [0.0, 1.0])

    LJ_Pol2.addInteractionGroup(pol2_set, pol2_set)
    for i in range(n_chromatin - 1):
        LJ_Pol2.addExclusion(i, i+1)
    system.addForce(LJ_Pol2)

    wall_expr = ("k_wall*(step(-x)*x^2 + step(x-L)*(x-L)^2 + "
                 "step(-y)*y^2 + step(y-L)*(y-L)^2 + "
                 "step(-z)*z^2 + step(z-L)*(z-L)^2)")
    ConfiningWall = mm.CustomExternalForce(wall_expr)
    ConfiningWall.addGlobalParameter('k_wall', K_WALL * KBT_MAP / SIGMA_MAP**2)
    ConfiningWall.addGlobalParameter('L', box_L)
    for i in range(nparticles):
        ConfiningWall.addParticle(i, [])
    system.addForce(ConfiningWall)

    platform = mm.Platform.getPlatformByName(args.platform)
    prop = {"Precision": "mixed"} if args.platform == "CUDA" else {}
    integrator = mm.BrownianIntegrator(TEMPERATURE, GAMMA_FRIC, DT_PS)

    simulation = app.Simulation(topology, system, integrator, platform, prop)
    simulation.context.setPositions(positions)

    print("Minimizing energy...")
    simulation.minimizeEnergy()

    print(f"Pre-equilibration: {EQUILIBRATION_STEPS} steps "
          f"({EQUILIBRATION_STEPS * dt_star:g} tau0), transcription off.")
    for done in range(0, EQUILIBRATION_STEPS, 100000):
        n_steps = min(100000, EQUILIBRATION_STEPS - done)
        simulation.step(n_steps)
        print(f"  Equilibration: {done + n_steps}/{EQUILIBRATION_STEPS} steps")

    state = simulation.context.getState(getPositions=True)
    equilibrated_positions = state.getPositions(asNumpy=True).value_in_unit(nanometer)
    write_config_pdb(equilibrated_positions / SIGMA_MAP * COORD_SCALE * 10.0)
    print(f"Equilibrated configuration saved to {OUTPUT_FILENAME}.")

    simulation.context.setTime(0.0 * picosecond)
    simulation.currentStep = 0

    dcd_reporter = DCDReporter('trajectory.dcd', 80000)
    simulation.reporters.append(dcd_reporter)
    simulation.reporters.append(StateDataReporter(
        "energy_log.csv", reportInterval=80000,
        step=True, potentialEnergy=True, temperature=True, separator=','))

    Trans_times = 0
    tau1_list, tau2_list = [], []
    pol_free_since = {pid: 0.0 for pid in pol2_indices}

    gene_ki_stats = {}
    for gene in genes:
        prom_idx = gene['promoter']
        gene_ki_stats[prom_idx] = {
            'gene_idx': genes.index(gene),
            'direction': gene['direction'],
            'initiation_times': [],
            'steady_initiation_count': 0,
            'last_output_count': 0,
            'last_output_time': 0.0,
        }
    steady_start_time = None

    f_ki = open("log_ki.csv", "w")
    ki_header = ["Frame","Time"] + [
        f"Gene{gi}_{s}" for prom_idx in sorted(gene_ki_stats)
        for gi in [gene_ki_stats[prom_idx]['gene_idx']]
        for s in ["cum_ki","inst_ki"]
    ]
    f_ki.write(",".join(ki_header) + "\n")

    f_timing   = open("log_tau.csv", "w")
    f_timing.write("Event,Pol_ID,Start,End,Duration(Tau)\n")
    f_active   = open("log_active.csv", "w")
    f_active.write("Frame,Time,Active_Count\n")
    f_finished = open("log_finished.csv", "w")
    f_finished.write("Frame,Time,Finished_Count\n")
    if args.system == "single":
        f_spacing = open("log_spacings.csv", "w")
        f_spacing.write("Frame,Time,Spacings\n")

    def dist(p1, p2):
        return np.linalg.norm(p1 - p2)

    total_cycles    = 800000
    steps_per_cycle = 1000

    print("Main loop starting...")

    active_transcripts = {}

    for cycle in range(total_cycles):
        simulation.step(steps_per_cycle)
        state = simulation.context.getState(getPositions=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(mm.unit.nanometer)
        time_ps = state.getTime().value_in_unit(mm.unit.picosecond)
        current_time = time_ps / TAU_MAP

        force_changed = False
        lj_changed    = False

        occupied_beads = {d['current_bead'] for d in active_transcripts.values()}
        free_pols = {p for p in pol2_indices if p not in active_transcripts}

        potential_bindings = []
        for gene in genes:
            prom_idx = gene['promoter']
            if prom_idx not in occupied_beads:
                prom_pos = pos[prom_idx]
                for pol_idx in free_pols:
                    if dist(pos[pol_idx], prom_pos) < capture_radius * SIGMA_MAP:
                        potential_bindings.append({
                            'pol_idx': pol_idx, 'site_idx': prom_idx,
                            'gene_info': gene
                        })

        if potential_bindings:
            random.shuffle(potential_bindings)
            committed_pols  = set()
            committed_sites = set()
            for event in potential_bindings:
                pol_idx, site_idx = event['pol_idx'], event['site_idx']
                if pol_idx not in committed_pols and site_idx not in committed_sites:
                    committed_pols.add(pol_idx)
                    committed_sites.add(site_idx)

                    bid = bond_map[pol_idx][site_idx]
                    TranscriptionForce.setBondParameters(
                        bid, int(pol_idx), int(site_idx), [k_trans_nm, r0_bind_nm])
                    force_changed = True

                    if pol_idx in pol_free_since:
                        last_free = pol_free_since.pop(pol_idx)
                        tau2 = current_time - last_free
                        tau2_list.append(tau2)
                        f_timing.write(
                            f"Search_End,{pol_idx},{last_free:.4f},"
                            f"{current_time:.4f},{tau2:.4f}\n")

                    prom_idx = site_idx
                    if prom_idx in gene_ki_stats:
                        gene_ki_stats[prom_idx]['initiation_times'].append(current_time)
                        gene_ki_stats[prom_idx]['steady_initiation_count'] += 1
                        if steady_start_time is None:
                            steady_start_time = current_time

                    gene = event['gene_info']
                    dwell = int(random.expovariate(1.0 / mean_prom_steps))
                    active_transcripts[pol_idx] = {
                        'type': 'gene_transcription',
                        'current_bead': site_idx,
                        'terminator_bead': gene['terminator'],
                        'direction': gene['direction'],
                        'elapsed_steps': 0,
                        'bind_time': current_time,
                        'assigned_promoter_steps': dwell,
                    }
                    print(f"[{cycle}] INIT: Pol {pol_idx} -> Promoter {site_idx}"
                          f" (dwell={dwell})")

        to_remove = []
        for pol_idx, data in list(active_transcripts.items()):
            data['elapsed_steps'] += steps_per_cycle

            if data.get('type') == 'gene_transcription':
                bead = data['current_bead']
                required = (data['assigned_promoter_steps']
                            if bead in promoter_indices
                            else steps_per_bead)

                if data['elapsed_steps'] >= required:
                    if data['current_bead'] == data['terminator_bead']:

                        bid = bond_map[pol_idx][data['current_bead']]
                        TranscriptionForce.setBondParameters(
                            bid, int(pol_idx), int(data['current_bead']),
                            [0.0, r0_bind_nm])
                        tau1 = current_time - data['bind_time']
                        tau1_list.append(tau1)
                        f_timing.write(
                            f"Trans_End,{pol_idx},{data['bind_time']:.4f},"
                            f"{current_time:.4f},{tau1:.4f}\n")
                        pol_free_since[pol_idx] = current_time
                        to_remove.append(pol_idx)
                        Trans_times += 1

                        LJ_Pol2.setParticleParameters(
                            int(pol_idx), [eps_pol2_val, 1.0])
                        lj_changed    = True
                        force_changed = True
                        print(f"[{cycle}] TERM: Pol {pol_idx} done."
                              f"  Total: {Trans_times}")

                    else:

                        curr_bead = data['current_bead']
                        next_bead = curr_bead + data['direction']
                        data['elapsed_steps'] = 0

                        curr_bid = bond_map[pol_idx][curr_bead]
                        TranscriptionForce.setBondParameters(
                            curr_bid, int(pol_idx), int(curr_bead),
                            [0.0, r0_bind_nm])
                        next_bid = bond_map[pol_idx][next_bead]
                        TranscriptionForce.setBondParameters(
                            next_bid, int(pol_idx), int(next_bead),
                            [k_trans_nm, r0_bind_nm])

                        if curr_bead in promoter_indices:
                            LJ_Pol2.setParticleParameters(
                                int(pol_idx), [eps_pol2_val, 2.0])
                            lj_changed = True
                            print(f"[{cycle}] ESCAPE: Pol {pol_idx}"
                                  f" left promoter {curr_bead}.")

                        data['current_bead'] = next_bead
                        force_changed = True

        for p in to_remove:
            del active_transcripts[p]

        if force_changed:
            TranscriptionForce.updateParametersInContext(simulation.context)
        if lj_changed:
            LJ_Pol2.updateParametersInContext(simulation.context)

        if args.system == "single":
            if cycle % 20 == 0:
                n_active = len(active_transcripts)
                gene_beads = [d['current_bead'] for d in active_transcripts.values()
                              if d.get('type') == 'gene_transcription']
                if len(gene_beads) > 1:
                    srt = sorted(gene_beads)
                    spacings = [srt[i+1]-srt[i] for i in range(len(srt)-1)]
                else:
                    spacings = []

                f_active.write(f"{cycle},{current_time:.4f},{n_active}\n")
                f_active.flush()
                f_finished.write(f"{cycle},{current_time:.4f},{Trans_times}\n")
                f_finished.flush()
                f_spacing.write(
                    f"{cycle},{current_time:.4f},"
                    f"{';'.join(map(str,spacings))}\n")
                f_spacing.flush()

                ki_row = [str(cycle), f"{current_time:.4f}"]
                for prom_idx in sorted(gene_ki_stats):
                    st = gene_ki_stats[prom_idx]
                    dt = current_time - st['last_output_time']
                    dc = st['steady_initiation_count'] - st['last_output_count']
                    inst_ki = dc/dt if dt > 0 else 0.0
                    dur = (current_time - steady_start_time
                           if steady_start_time else 0.0)
                    cum_ki = st['steady_initiation_count']/dur if dur > 0 else 0.0
                    ki_row += [f"{cum_ki:.6e}", f"{inst_ki:.6e}"]
                    st['last_output_count'] = st['steady_initiation_count']
                    st['last_output_time']  = current_time
                f_ki.write(",".join(ki_row) + "\n")
                f_ki.flush()
        else:
            if cycle % 2 == 0:
                n_active = len(active_transcripts)

                f_active.write(f"{cycle},{current_time:.4f},{n_active}\n")
                f_active.flush()
                f_finished.write(f"{cycle},{current_time:.4f},{Trans_times}\n")
                f_finished.flush()

                ki_row = [str(cycle), f"{current_time:.4f}"]
                for prom_idx in sorted(gene_ki_stats):
                    st = gene_ki_stats[prom_idx]
                    dt = current_time - st['last_output_time']
                    dc = st['steady_initiation_count'] - st['last_output_count']
                    inst_ki = dc/dt if dt > 0 else 0.0
                    dur = (current_time - steady_start_time
                           if steady_start_time else 0.0)
                    cum_ki = st['steady_initiation_count']/dur if dur > 0 else 0.0
                    ki_row += [f"{cum_ki:.6e}", f"{inst_ki:.6e}"]
                    st['last_output_count'] = st['steady_initiation_count']
                    st['last_output_time']  = current_time
                f_ki.write(",".join(ki_row) + "\n")
                f_ki.flush()

    if args.system == "single":
        for fh in [f_ki, f_timing, f_active, f_finished, f_spacing]:
            fh.close()
    else:
        for fh in [f_ki, f_timing, f_active, f_finished]:
            fh.close()

    print(f"\nDONE. Wall time: {time.time()-start_time_wall:.1f} s")

if __name__ == "__main__":
    main()

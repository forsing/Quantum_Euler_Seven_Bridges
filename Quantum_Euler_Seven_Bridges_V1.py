# Quantum_Euler_Seven_Bridges 



# =============================================================================
# Quantum_Euler_Seven_Bridges_V1.py
# =============================================================================
#
# Quantum Euler Seven Bridges V1
#
# Euler Complex Exponential
# Directed Quantum Transition Memory
# Quantum Phase Interference
# Dynamic Euler Multigraph
# Seven-Edge Joint Distribution
# Connected Components
# Odd-Degree Vertex Geometry
# Exact Graph Normalization
# Exact Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_VERTICES = 3
N_EDGE_TYPES = 6

TOTAL_QUBITS = 6
HILBERT_DIM = 64

BLOCK_WIDTH = 6

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

DETAILS = False

EPS = 1.0e-14

TWO_PI = 2.0 * math.pi

PHASE_LIMIT = 21
N_PHASES = 43

PHASE_VALUES = np.arange(
    -PHASE_LIMIT,
    PHASE_LIMIT + 1,
    dtype=np.int64,
)

PHASE_STRENGTHS = (
    0.50,
    1.00,
    1.50,
)

QUANTUM_POWERS = (
    0.25,
    0.50,
    1.00,
    2.00,
    4.00,
    8.00,
)

GRAPH_POWERS = (
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
)


# =============================================================================
# EULER MULTIGRAPH
# =============================================================================
#
# Tri čvora predstavljaju:
#
# 0 = broj nije izvučen u posmatranom bloku
# 1 = broj se pojavio jednom
# 2 = broj se pojavio najmanje dva puta
#
# Svaki broj od 1 do 39 određuje jednu granu.
#
# Usmerenje ulazi u kvantno kolo.
#
# Eulerova topologija koristi neusmereni multigraf.
#
# =============================================================================

EDGE_TYPES = (
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (1, 2),
    (2, 2),
)

EDGE_INDEX = np.zeros(
    (N_VERTICES, N_VERTICES),
    dtype=np.int64,
)

for edge_index, (u, v) in enumerate(EDGE_TYPES):

    EDGE_INDEX[u, v] = edge_index
    EDGE_INDEX[v, u] = edge_index


EDGE_BITS = np.array(
    [
        1 << index
        for index in range(N_EDGE_TYPES)
    ],
    dtype=np.int64,
)


# Petlja doprinosi stepenu sa dva.
# Njena parnost se zato ne menja.

EDGE_PARITY = np.array(
    [
        (1 << u) ^ (1 << v)
        for u, v in EDGE_TYPES
    ],
    dtype=np.int64,
)


# =============================================================================
# GRAPH CLASSES
# =============================================================================
#
# Klasa 0: Jedna komponenta, 0 neparnih čvorova.
#          Eulerov ciklus.
#
# Klasa 1: Jedna komponenta, 2 neparna čvora.
#          Otvoren Eulerov put.
#
# Klasa 2: Dve komponente, 0 neparnih čvorova.
#
# Klasa 3: Dve komponente, 2 neparna čvora.
#
# Klasa 4: Tri komponente, 0 neparnih čvorova.
#
# Izolovani čvorovi bez grana ne računaju se kao komponente.
#
# =============================================================================

N_CLASSES = 5

GRAPH_CLASS_NAMES = (
    "Euler circuit",
    "Euler open trail",
    "Two components, even",
    "Two components, odd",
    "Three components",
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    phase_strength: float
    quantum_power: float
    graph_power: float


@dataclass
class TemporalGeometry:

    source: np.ndarray
    destination: np.ndarray
    phase_index: np.ndarray
    edges: np.ndarray


@dataclass
class QuantumMemory:

    transition_probability: np.ndarray
    phase_moment: np.ndarray
    transition_count: np.ndarray
    circuit: QuantumCircuit
    lookup: np.ndarray


@dataclass
class GraphMemory:

    observed: np.ndarray
    expected: np.ndarray
    log_enrichment: np.ndarray


@dataclass
class GraphTables:

    compositions: np.ndarray
    classes: np.ndarray
    topology: np.ndarray


@dataclass
class Evaluation:

    quantum_scores: np.ndarray
    edges: np.ndarray
    targets: np.ndarray
    target_classes: np.ndarray


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_weights: np.ndarray
    next_edges: np.ndarray
    graph_factors: np.ndarray
    memory_signature: np.ndarray
    history: np.ndarray
    next_class: int
    next_log_probability: float
    unconstrained_next: tuple


# =============================================================================
# NUMERICAL CHECKS
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(values, name):

    require(
        np.all(np.isfinite(values)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    require(
        matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1],
        f"{name}: neispravan oblik matrice.",
    )

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki podatak."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "postoje duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.int64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Pogresna reprezentacija kombinacija.",
    )

    return occupation


# =============================================================================
# DYNAMIC TEMPORAL GRAPH
# =============================================================================
#
# Za predikciju nakon kola t:
#
# A = prethodnih šest kola starijeg bloka
# B = poslednjih šest poznatih kola
#
# u = min(2, broj pojavljivanja u A)
# v = min(2, broj pojavljivanja u B)
#
# Svaki kandidat dobija svoju usmerenu granu u -> v.
#
# Dodatna faza čuva vremenski položaj pojavljivanja
# unutar oba bloka.
#
# =============================================================================

def build_temporal_geometry(occupation):

    n = len(occupation)

    cumulative = np.zeros(
        (n + 1, N_NUMBERS),
        dtype=np.int64,
    )

    cumulative[1:] = np.cumsum(
        occupation,
        axis=0,
    )

    times = np.arange(
        1,
        n + 1,
        dtype=np.int64,
    )

    middle = np.maximum(
        times - BLOCK_WIDTH,
        0,
    )

    start = np.maximum(
        times - 2 * BLOCK_WIDTH,
        0,
    )

    older_counts = (
        cumulative[middle]
        - cumulative[start]
    )

    recent_counts = (
        cumulative[times]
        - cumulative[middle]
    )

    source = np.minimum(
        older_counts,
        2,
    ).astype(np.int64)

    destination = np.minimum(
        recent_counts,
        2,
    ).astype(np.int64)

    # Vremenski položaj je kodiran celobrojnim momentom.
    #
    # Najnovije kolo ima doprinos 6.
    # Najstarije kolo unutar bloka ima doprinos 1.

    recent_moment = np.zeros_like(
        occupation
    )

    older_moment = np.zeros_like(
        occupation
    )

    for lag in range(BLOCK_WIDTH):

        coefficient = (
            BLOCK_WIDTH - lag
        )

        if lag < n:

            recent_moment[lag:] += (
                coefficient
                * occupation[:n - lag]
            )

        old_lag = (
            lag + BLOCK_WIDTH
        )

        if old_lag < n:

            older_moment[old_lag:] += (
                coefficient
                * occupation[:n - old_lag]
            )

    phase_difference = (
        recent_moment - older_moment
    )

    phase_index = (
        phase_difference + PHASE_LIMIT
    ).astype(np.int64)

    require(
        np.all(
            (phase_index >= 0)
            & (phase_index < N_PHASES)
        ),
        "Neispravan indeks Eulerove faze.",
    )

    edges = EDGE_INDEX[
        source,
        destination,
    ]

    return TemporalGeometry(
        source=source,
        destination=destination,
        phase_index=phase_index,
        edges=edges,
    )


# =============================================================================
# EULER GRAPH TOPOLOGY
# =============================================================================

def component_count(edge_mask):

    active = set()

    adjacency = [
        set()
        for _ in range(N_VERTICES)
    ]

    for index, (u, v) in enumerate(EDGE_TYPES):

        if edge_mask & (1 << index):

            active.add(u)
            active.add(v)

            adjacency[u].add(v)
            adjacency[v].add(u)

    if not active:
        return 0

    visited = set()

    components = 0

    for start in sorted(active):

        if start in visited:
            continue

        components += 1

        stack = [start]

        visited.add(start)

        while stack:

            current = stack.pop()

            for neighbor in adjacency[current]:

                if neighbor not in visited:

                    visited.add(neighbor)
                    stack.append(neighbor)

    return components


def classify_topology(
    edge_mask,
    parity_mask,
):

    components = component_count(
        int(edge_mask)
    )

    odd_vertices = int(
        parity_mask
    ).bit_count()

    if components == 1:

        if odd_vertices == 0:
            return 0

        if odd_vertices == 2:
            return 1

    if components == 2:

        if odd_vertices == 0:
            return 2

        if odd_vertices == 2:
            return 3

    if components == 3 and odd_vertices == 0:
        return 4

    return -1


def build_topology_table():

    topology = np.full(
        (
            1 << N_EDGE_TYPES,
            1 << N_VERTICES,
        ),
        -1,
        dtype=np.int64,
    )

    for edge_mask in range(
        1,
        1 << N_EDGE_TYPES,
    ):

        for parity_mask in range(
            1 << N_VERTICES
        ):

            topology[
                edge_mask,
                parity_mask,
            ] = classify_topology(
                edge_mask,
                parity_mask,
            )

    return topology


# =============================================================================
# ENUMERATION OF EDGE MULTIPLICITIES
# =============================================================================
#
# Sedam grana može biti raspoređeno u šest tipova.
#
# Broj mogućih vektora multipliciteta:
#
# C(7 + 6 - 1, 6 - 1) = 792
#
# To omogućava egzaktnu normalizaciju bez enumeracije
# svih pojedinačnih kombinacija 7/39.
#
# =============================================================================

def generate_compositions(total, parts):

    if parts == 1:

        yield (total,)
        return

    for value in range(total + 1):

        for remainder in generate_compositions(
            total - value,
            parts - 1,
        ):

            yield (
                value,
            ) + remainder


def build_graph_tables():

    compositions = np.asarray(
        list(
            generate_compositions(
                DRAW_SIZE,
                N_EDGE_TYPES,
            )
        ),
        dtype=np.int64,
    )

    require(
        len(compositions) == math.comb(
            DRAW_SIZE + N_EDGE_TYPES - 1,
            N_EDGE_TYPES - 1,
        ),
        "Pogresan broj grafovskih kompozicija.",
    )

    topology = build_topology_table()

    classes = np.empty(
        len(compositions),
        dtype=np.int64,
    )

    for index, composition in enumerate(compositions):

        edge_mask = 0
        parity_mask = 0

        for edge, multiplicity in enumerate(
            composition
        ):

            if multiplicity > 0:

                edge_mask |= (
                    1 << edge
                )

            if multiplicity % 2 == 1:

                parity_mask ^= int(
                    EDGE_PARITY[edge]
                )

        graph_class = int(
            topology[
                edge_mask,
                parity_mask,
            ]
        )

        require(
            graph_class >= 0,
            "Nepoznata Eulerova klasa.",
        )

        classes[index] = graph_class

    return GraphTables(
        compositions=compositions,
        classes=classes,
        topology=topology,
    )


# =============================================================================
# HISTORICAL GRAPH CLASSES
# =============================================================================

def observed_graph_classes(
    edges,
    targets,
    topology,
):

    require(
        edges.shape == targets.shape,
        "Neuskladjene istorijske grane.",
    )

    rows, selected = np.nonzero(
        targets
    )

    require(
        len(selected) == len(targets) * DRAW_SIZE,
        "Istorijska kombinacija nema sedam grana.",
    )

    selected_edges = edges[
        rows,
        selected,
    ].reshape(
        len(targets),
        DRAW_SIZE,
    )

    edge_masks = np.bitwise_or.reduce(
        EDGE_BITS[selected_edges],
        axis=1,
    )

    parity_masks = np.bitwise_xor.reduce(
        EDGE_PARITY[selected_edges],
        axis=1,
    )

    classes = topology[
        edge_masks,
        parity_masks,
    ]

    require(
        np.all(classes >= 0),
        "Neispravna istorijska Eulerova klasa.",
    )

    return classes


# =============================================================================
# QUANTUM PHASE GEOMETRY
# =============================================================================

def phase_angles(strength):

    return (
        TWO_PI
        * strength
        * PHASE_VALUES.astype(np.float64)
        / N_PHASES
    )


# =============================================================================
# DIRECTED QUANTUM TRANSITION MEMORY
# =============================================================================
#
# Dve koherentne grane:
#
# b = 0 : kandidat nije izvučen u narednom kolu
# b = 1 : kandidat je izvučen u narednom kolu
#
# Za svaki usmereni prelaz u -> v uči se:
#
# p_b(v | u)
#
# i kompleksni fazni moment:
#
# m_b(u,v) = E[exp(i*theta) | b,u,v]
#
# Priprema kvantnog stanja koristi:
#
# sqrt(p_b(v|u))
#
# i relativnu fazu naučenog kompleksnog momenta.
#
# =============================================================================

def estimate_transition_memory(
    geometry,
    occupation,
    history_end,
    phase_strength,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica kvantnog ucenja.",
    )

    source = geometry.source[
        :history_end - 1
    ].reshape(-1)

    destination = geometry.destination[
        :history_end - 1
    ].reshape(-1)

    phase_index = geometry.phase_index[
        :history_end - 1
    ].reshape(-1)

    outcomes = occupation[
        1:history_end
    ].reshape(-1)

    angles = phase_angles(
        phase_strength
    )

    phase = angles[
        phase_index
    ]

    indices = (
        outcomes * N_VERTICES * N_VERTICES
        + source * N_VERTICES
        + destination
    )

    shape = (
        2,
        N_VERTICES,
        N_VERTICES,
    )

    size = (
        2 * N_VERTICES * N_VERTICES
    )

    counts = np.bincount(
        indices,
        minlength=size,
    ).reshape(shape).astype(np.float64)

    real_sum = np.bincount(
        indices,
        weights=np.cos(phase),
        minlength=size,
    ).reshape(shape)

    imag_sum = np.bincount(
        indices,
        weights=np.sin(phase),
        minlength=size,
    ).reshape(shape)

    # Eulerova formula:
    #
    # exp(i*theta) = cos(theta) + i*sin(theta)

    complex_sum = (
        real_sum + 1j * imag_sum
    )

    # Jedan dodatni neutralni doprinos u imenitelju
    # smanjuje faznu sigurnost kod malog broja prelaza.

    phase_moment = (
        complex_sum / (counts + 1.0)
    )

    require(
        np.all(
            np.abs(phase_moment)
            <= 1.0 + 1.0e-12
        ),
        "Neispravan kompleksni fazni moment.",
    )

    probabilities = np.zeros_like(
        counts
    )

    pooled = counts.sum(
        axis=0
    )

    for branch in range(2):

        for u in range(N_VERTICES):

            row = counts[
                branch,
                u,
            ]

            total = float(
                row.sum()
            )

            if total > 0.0:

                probabilities[
                    branch,
                    u,
                ] = row / total

            else:

                pooled_row = pooled[u]

                pooled_total = float(
                    pooled_row.sum()
                )

                if pooled_total > 0.0:

                    probabilities[
                        branch,
                        u,
                    ] = pooled_row / pooled_total

                else:

                    # Potpuno nepoznato stanje ostaje u
                    # sopstvenom čvoru sa obe iste grane.

                    probabilities[
                        branch,
                        u,
                        u,
                    ] = 1.0

    require(
        np.allclose(
            probabilities.sum(axis=2),
            1.0,
            atol=1.0e-12,
            rtol=1.0e-12,
        ),
        "Usmerene kvantne tranzicije nisu normalizovane.",
    )

    expected_count = (
        (history_end - 1) * N_NUMBERS
    )

    require(
        int(counts.sum()) == expected_count,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    return (
        probabilities,
        phase_moment,
        counts,
    )


# =============================================================================
# UNITARY STATE PREPARATION
# =============================================================================
#
# Householderova refleksija priprema realne amplitude
# usmerenog prelaza.
#
# H |0> = sum_v sqrt(p_v) |v>
#
# =============================================================================

def householder_preparation(probabilities):

    amplitudes = np.zeros(
        4,
        dtype=np.float64,
    )

    amplitudes[:N_VERTICES] = np.sqrt(
        probabilities
    )

    require(
        abs(
            float(
                np.dot(
                    amplitudes,
                    amplitudes,
                )
            ) - 1.0
        ) < 1.0e-10,
        "Neispravne tranzicione amplitude.",
    )

    initial = np.zeros(
        4,
        dtype=np.float64,
    )

    initial[0] = 1.0

    difference = initial - amplitudes

    norm = float(
        np.linalg.norm(
            difference
        )
    )

    if norm < 1.0e-13:

        operator = np.eye(
            4,
            dtype=np.complex128,
        )

    else:

        direction = difference / norm

        operator = (
            np.eye(4)
            - 2.0
            * np.outer(
                direction,
                direction,
            )
        ).astype(np.complex128)

    check_unitary(
        operator,
        "Householder preparation",
    )

    require(
        np.allclose(
            operator[:, 0],
            amplitudes,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Priprema tranzicionih amplituda nije ispravna.",
    )

    return operator


# =============================================================================
# COMPLEX PHASE QUBIT
# =============================================================================
#
# Za kompleksni moment:
#
# m = r * exp(i*phi)
#
# bira se ugao beta tako da:
#
# sin(2*beta) = r
#
# Kvantno stanje faznog kubita:
#
# cos(beta)|0> + exp(i*phi)*sin(beta)|1>
#
# Posle oduzimanja ulazne faze theta i Hadamardove kapije:
#
# P(0) = (1 + Re(m*exp(-i*theta))) / 2
#
# =============================================================================

def phase_rotation(moment):

    radius = min(
        1.0,
        max(
            0.0,
            float(abs(moment)),
        ),
    )

    beta = 0.5 * math.asin(
        radius
    )

    phi = float(
        np.angle(moment)
    )

    cosine = math.cos(
        beta
    )

    sine = math.sin(
        beta
    )

    phase = np.exp(
        1j * phi
    )

    operator = np.array(
        [
            [
                cosine,
                -np.conjugate(phase) * sine,
            ],
            [
                phase * sine,
                cosine,
            ],
        ],
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Euler phase rotation",
    )

    return operator


# =============================================================================
# CONDITIONAL TRANSITION UNITARY
# =============================================================================

def local_transition_unitary(
    probabilities,
    moments,
):

    preparation = householder_preparation(
        probabilities
    )

    # Registar destinacije koristi q0 i q1.
    # Fazni kubit koristi q2.

    destination_operator = np.kron(
        np.eye(
            2,
            dtype=np.complex128,
        ),
        preparation,
    )

    phase_operator = np.eye(
        8,
        dtype=np.complex128,
    )

    for destination in range(N_VERTICES):

        indices = [
            destination,
            destination + 4,
        ]

        phase_operator[
            np.ix_(
                indices,
                indices,
            )
        ] = phase_rotation(
            moments[destination]
        )

    unitary = (
        phase_operator
        @ destination_operator
    )

    check_unitary(
        unitary,
        "Local Euler transition unitary",
    )

    return unitary


# =============================================================================
# QISKIT SIX-QUBIT EULER CIRCUIT
# =============================================================================
#
# q0, q1 : odredišni čvor
# q2     : fazna interferencija
# q3, q4 : izvorni čvor
# q5     : dve kvantne memorijske grane
#
# =============================================================================

def build_euler_circuit(
    probabilities,
    moments,
):

    operator = np.eye(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    for branch in range(2):

        for source in range(N_VERTICES):

            local = local_transition_unitary(
                probabilities[
                    branch,
                    source,
                ],
                moments[
                    branch,
                    source,
                ],
            )

            start = (
                branch * 32
                + source * 8
            )

            operator[
                start:start + 8,
                start:start + 8,
            ] = local

    check_unitary(
        operator,
        "Euler quantum memory",
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    # Koherentna priprema dve memorijske grane.

    circuit.h(5)

    circuit.append(
        UnitaryGate(
            operator,
            label="EulerMemory",
        ),
        [0, 1, 2, 3, 4, 5],
    )

    return circuit


# =============================================================================
# QISKIT QUANTUM EVOLUTION
# =============================================================================

def qiskit_transition_probabilities(
    circuit,
    source,
    theta,
):

    require(
        0 <= source < N_VERTICES,
        "Neispravan izvorni cvor.",
    )

    initial = Statevector.from_int(
        int(source) * 8,
        HILBERT_DIM,
    )

    evolved = initial.evolve(
        circuit
    )

    measurement = QuantumCircuit(
        TOTAL_QUBITS
    )

    measurement.p(
        -float(theta),
        2,
    )

    measurement.h(2)

    final_state = evolved.evolve(
        measurement
    )

    amplitudes = np.asarray(
        final_state.data,
        dtype=np.complex128,
    ).reshape(
        2,
        4,
        2,
        4,
    )

    born = np.abs(
        amplitudes
    ) ** 2

    require(
        abs(
            float(born.sum()) - 1.0
        ) < 1.0e-9,
        "Qiskit Eulerova evolucija nije normalizovana.",
    )

    destination_leakage = float(
        born[:, :, :, 3].sum()
    )

    require(
        destination_leakage < 1.0e-10,
        "Amplituda je presla u nepostojeci cetvrti cvor.",
    )

    # Uslovljavanje na koherentnu memorijsku granu.
    # Svaka grana ima početnu masu 1/2.

    constructive = (
        2.0
        * born[
            :,
            source,
            0,
            :N_VERTICES,
        ]
    )

    require(
        np.all(constructive >= 0.0)
        and np.all(constructive <= 1.0 + 1.0e-10),
        "Neispravna Bornova verovatnoca.",
    )

    return constructive


# =============================================================================
# QUANTUM PREDICTIVE LOOKUP
# =============================================================================
#
# Tri moguća izvora i 43 vremenske faze.
#
# Svaki ulaz prolazi kroz Qiskit Statevector.evolve.
#
# Tabela predstavlja keširanje svih diskretnih kvantnih
# ulaza, a ne zamenu kvantne evolucije klasičnim modelom.
#
# =============================================================================

def build_quantum_lookup(
    circuit,
    phase_strength,
):

    angles = phase_angles(
        phase_strength
    )

    lookup = np.empty(
        (
            N_VERTICES,
            N_VERTICES,
            N_PHASES,
        ),
        dtype=np.float64,
    )

    for source in range(N_VERTICES):

        for phase_index, theta in enumerate(angles):

            probabilities = qiskit_transition_probabilities(
                circuit,
                source,
                theta,
            )

            miss = probabilities[0]
            hit = probabilities[1]

            # Ograničeni odnos dve konstruktivne kvantne
            # verovatnoće.
            #
            # Jednaki izlazi daju neutralan log-odnos.
            # Nulte amplitude ne stvaraju beskonačne rezultate.

            score = (
                np.log1p(hit)
                - np.log1p(miss)
            )

            lookup[
                source,
                :,
                phase_index,
            ] = score

    check_finite(
        lookup,
        "Quantum Euler lookup",
    )

    return lookup


def fit_quantum_memory(
    geometry,
    occupation,
    history_end,
    phase_strength,
):

    (
        probabilities,
        moments,
        counts,
    ) = estimate_transition_memory(
        geometry,
        occupation,
        history_end,
        phase_strength,
    )

    circuit = build_euler_circuit(
        probabilities,
        moments,
    )

    lookup = build_quantum_lookup(
        circuit,
        phase_strength,
    )

    return QuantumMemory(
        transition_probability=probabilities,
        phase_moment=moments,
        transition_count=counts,
        circuit=circuit,
        lookup=lookup,
    )


# =============================================================================
# ELEMENTARY SYMMETRIC POLYNOMIALS
# =============================================================================
#
# Za svaki tip grane e:
#
# G_e(z) = product_(i:type(i)=e) (1 + w_i*z)
#
# Koeficijent uz z^k predstavlja zbir proizvoda masa
# svih načina izbora k različitih grana tog tipa.
#
# =============================================================================

def edge_polynomials(
    weights,
    edges,
):

    require(
        weights.ndim == 2
        and weights.shape == edges.shape,
        "Neispravni grafovski polinomi.",
    )

    batch, size = weights.shape

    coefficients = np.zeros(
        (
            batch,
            N_EDGE_TYPES,
            DRAW_SIZE + 1,
        ),
        dtype=np.float64,
    )

    coefficients[:, :, 0] = 1.0

    rows = np.arange(
        batch
    )

    for index in range(size):

        edge = edges[
            :,
            index,
        ]

        current = coefficients[
            rows,
            edge,
            :,
        ].copy()

        current[:, 1:] += (
            weights[:, index, None]
            * current[:, :-1].copy()
        )

        coefficients[
            rows,
            edge,
            :,
        ] = current

    return coefficients


# =============================================================================
# EXACT GRAPH PARTITION
# =============================================================================
#
# Za svih 792 vektora multipliciteta:
#
# Z(c) = product_e coefficient_e(c_e)
#
# Zatim se mase grupišu prema Eulerovoj topologiji.
#
# =============================================================================

def partition_from_polynomials(
    coefficients,
    tables,
):

    batch = len(coefficients)

    result = np.zeros(
        (
            batch,
            N_CLASSES,
        ),
        dtype=np.float64,
    )

    block_size = 128

    for start in range(
        0,
        batch,
        block_size,
    ):

        end = min(
            start + block_size,
            batch,
        )

        local = coefficients[
            start:end
        ]

        masses = np.ones(
            (
                end - start,
                len(tables.compositions),
            ),
            dtype=np.float64,
        )

        for edge in range(N_EDGE_TYPES):

            masses *= local[
                :,
                edge,
                tables.compositions[:, edge],
            ]

        for graph_class in range(N_CLASSES):

            indices = np.flatnonzero(
                tables.classes == graph_class
            )

            result[
                start:end,
                graph_class,
            ] = masses[
                :,
                indices,
            ].sum(axis=1)

    check_finite(
        result,
        "Euler graph partition",
    )

    require(
        np.all(result >= 0.0),
        "Negativna grafovska masa.",
    )

    return result


def exact_graph_partition(
    weights,
    edges,
    tables,
):

    coefficients = edge_polynomials(
        weights,
        edges,
    )

    return partition_from_polynomials(
        coefficients,
        tables,
    )


# =============================================================================
# STRUCTURAL EXPOSURE
# =============================================================================
#
# Neke Eulerove topologije su mnogo brojnije od drugih.
#
# Zato se opažena istorijska masa poredi sa brojem
# kombinatorno dostupnih grafova iste klase.
#
# Ovo je kombinatorna korekcija izloženosti.
# Konačna prediktivna raspodela zavisi od kvantnih
# amplituda i naučene grafovske strukture.
#
# =============================================================================

def graph_exposure(
    edges,
    tables,
):

    neutral = np.ones(
        edges.shape,
        dtype=np.float64,
    )

    counts = exact_graph_partition(
        neutral,
        edges,
        tables,
    )

    total = float(
        math.comb(
            N_NUMBERS,
            DRAW_SIZE,
        )
    )

    require(
        np.allclose(
            counts.sum(axis=1),
            total,
            atol=1.0e-5,
            rtol=1.0e-12,
        ),
        "Grafovske klase ne pokrivaju sve kombinacije.",
    )

    return counts / total


# =============================================================================
# GRAPH MEMORY
# =============================================================================

def fit_graph_memory(
    geometry,
    occupation,
    history_end,
    tables,
    exposure,
):

    history_edges = geometry.edges[
        :history_end - 1
    ]

    targets = occupation[
        1:history_end
    ]

    classes = observed_graph_classes(
        history_edges,
        targets,
        tables.topology,
    )

    observed = np.bincount(
        classes,
        minlength=N_CLASSES,
    ).astype(np.float64)

    expected = exposure[
        :history_end - 1
    ].sum(axis=0)

    require(
        abs(
            float(observed.sum())
            - (history_end - 1)
        ) < 1.0e-8,
        "Neispravna istorijska grafovska memorija.",
    )

    # Stabilizovan odnos opažene mase i kombinatorne
    # izloženosti za svaku Eulerovu klasu.

    log_enrichment = (
        np.log1p(observed)
        - np.log1p(expected)
    )

    check_finite(
        log_enrichment,
        "Euler graph enrichment",
    )

    return GraphMemory(
        observed=observed,
        expected=expected,
        log_enrichment=log_enrichment,
    )


def graph_factors(
    graph_memory,
    graph_power,
):

    values = (
        graph_power
        * graph_memory.log_enrichment
    )

    values -= np.max(
        values
    )

    factors = np.exp(
        values
    )

    require(
        np.all(factors > 0.0),
        "Neispravni Eulerovi faktori.",
    )

    return factors


# =============================================================================
# QUANTUM EDGE WEIGHTS
# =============================================================================

def quantum_edge_weights(
    scores,
    quantum_power,
):

    scaled = (
        quantum_power * scores
    )

    scaled -= np.max(
        scaled,
        axis=-1,
        keepdims=True,
    )

    weights = np.exp(
        scaled
    )

    check_finite(
        weights,
        "Quantum edge weights",
    )

    require(
        np.all(weights > 0.0),
        "Neispravne mase kvantnih grana.",
    )

    return weights


# =============================================================================
# PREPARE CHRONOLOGICAL EVALUATION
# =============================================================================

def prepare_evaluation(
    geometry,
    occupation,
    quantum_memory,
    tables,
    target_start,
    target_end,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravne evaluacione granice.",
    )

    section = slice(
        target_start - 1,
        target_end - 1,
    )

    scores = quantum_memory.lookup[
        geometry.source[section],
        geometry.destination[section],
        geometry.phase_index[section],
    ]

    edges = geometry.edges[
        section
    ]

    targets = occupation[
        target_start:target_end
    ]

    classes = observed_graph_classes(
        edges,
        targets,
        tables.topology,
    )

    return Evaluation(
        quantum_scores=scores,
        edges=edges,
        targets=targets,
        target_classes=classes,
    )


# =============================================================================
# JOINT NEGATIVE LOG LIKELIHOOD
# =============================================================================
#
# P(S) = F(class(S)) * product_(i in S) w_i / Z
#
# Z = sum_c F(c) * Z_c
#
# Svih sedam grana učestvuje u zajedničkom faktoru.
#
# =============================================================================

def joint_nll(
    weights,
    partition,
    factors,
    evaluation,
):

    normalization = partition @ factors

    require(
        np.all(normalization > 0.0),
        "Nulta normalizacija Eulerove raspodele.",
    )

    target_log_mass = (
        np.sum(
            np.log(weights)
            * evaluation.targets,
            axis=1,
        )
        + np.log(
            factors[
                evaluation.target_classes
            ]
        )
    )

    log_probability = (
        target_log_mass
        - np.log(normalization)
    )

    check_finite(
        log_probability,
        "Joint Euler log probability",
    )

    require(
        np.all(
            log_probability <= 1.0e-8
        ),
        "Verovatnoca kombinacije je veca od jedan.",
    )

    return float(
        -np.mean(log_probability)
    )


# =============================================================================
# CHRONOLOGICAL PARAMETER SELECTION
# =============================================================================

def select_parameters(
    geometry,
    occupation,
    train_end,
    validation_end,
    tables,
    exposure,
):

    best_nll = float("inf")
    best_parameters = None

    graph_memory = fit_graph_memory(
        geometry,
        occupation,
        train_end,
        tables,
        exposure,
    )

    factor_tables = {
        power: graph_factors(
            graph_memory,
            power,
        )
        for power in GRAPH_POWERS
    }

    for phase_strength in PHASE_STRENGTHS:

        quantum_memory = fit_quantum_memory(
            geometry,
            occupation,
            train_end,
            phase_strength,
        )

        evaluation = prepare_evaluation(
            geometry,
            occupation,
            quantum_memory,
            tables,
            train_end,
            validation_end,
        )

        for quantum_power in QUANTUM_POWERS:

            weights = quantum_edge_weights(
                evaluation.quantum_scores,
                quantum_power,
            )

            partition = exact_graph_partition(
                weights,
                evaluation.edges,
                tables,
            )

            for graph_power in GRAPH_POWERS:

                factors = factor_tables[
                    graph_power
                ]

                nll = joint_nll(
                    weights,
                    partition,
                    factors,
                    evaluation,
                )

                if nll < best_nll:

                    best_nll = nll

                    best_parameters = Parameters(
                        phase_strength=phase_strength,
                        quantum_power=quantum_power,
                        graph_power=graph_power,
                    )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return best_parameters, best_nll


# =============================================================================
# EXACT GLOBAL EULER MAP
# =============================================================================
#
# DP stanje:
#
# broj izabranih grana
# maska prisutnih tipova grana
# maska neparnih čvorova
# trenutna dužina uzastopnog niza
#
# Uključivanje grane:
#
# support_new = support OR edge_bit
#
# parity_new = parity XOR edge_parity
#
# Na završetku se dodaje naučeni Eulerov faktor.
#
# =============================================================================

def update_map_state(
    states,
    key,
    score,
    selected,
):

    existing = states.get(
        key
    )

    if existing is None:

        states[key] = (
            score,
            selected,
        )

    elif score > existing[0]:

        states[key] = (
            score,
            selected,
        )

    elif (
        score == existing[0]
        and selected < existing[1]
    ):

        states[key] = (
            score,
            selected,
        )


def exact_global_map(
    weights,
    edges,
    factors,
    topology,
    max_run=MAX_CONSECUTIVE,
):

    size = len(weights)

    require(
        len(edges) == size,
        "MAP: neispravne dimenzije.",
    )

    require(
        size >= DRAW_SIZE,
        "MAP: nedovoljno kandidata.",
    )

    require(
        np.all(weights > 0.0)
        and np.all(factors > 0.0),
        "MAP: nepozitivne mase.",
    )

    log_weights = np.log(
        weights
    )

    log_factors = np.log(
        factors
    )

    current = {
        (0, 0, 0, 0): (
            0.0,
            (),
        )
    }

    for index in range(size):

        number = index + 1

        remaining = (
            size - index - 1
        )

        edge = int(
            edges[index]
        )

        edge_bit = int(
            EDGE_BITS[edge]
        )

        parity_bit = int(
            EDGE_PARITY[edge]
        )

        following = {}

        for (
            count,
            support,
            parity,
            run,
        ), (
            score,
            selected,
        ) in current.items():

            # -------------------------------------------------------------
            # Grana nije uključena.
            # -------------------------------------------------------------

            if count + remaining >= DRAW_SIZE:

                key = (
                    count,
                    support,
                    parity,
                    0,
                )

                update_map_state(
                    following,
                    key,
                    score,
                    selected,
                )

            # -------------------------------------------------------------
            # Grana je uključena.
            # -------------------------------------------------------------

            if count >= DRAW_SIZE:
                continue

            if run >= max_run:
                continue

            new_count = (
                count + 1
            )

            if new_count + remaining < DRAW_SIZE:
                continue

            new_support = (
                support | edge_bit
            )

            new_parity = (
                parity ^ parity_bit
            )

            new_run = run + 1

            key = (
                new_count,
                new_support,
                new_parity,
                new_run,
            )

            update_map_state(
                following,
                key,
                score + log_weights[index],
                selected + (number,),
            )

        require(
            len(following) > 0,
            "Euler MAP nema dostupna stanja.",
        )

        current = following

    candidates = []

    for (
        count,
        support,
        parity,
        run,
    ), (
        score,
        selected,
    ) in current.items():

        if count != DRAW_SIZE:
            continue

        graph_class = int(
            topology[
                support,
                parity,
            ]
        )

        require(
            graph_class >= 0,
            "Neispravna zavrsna Eulerova klasa.",
        )

        total_score = (
            score
            + log_factors[graph_class]
        )

        candidates.append(
            (
                float(total_score),
                selected,
                graph_class,
            )
        )

    require(
        len(candidates) > 0,
        "Ne postoji dozvoljena NEXT kombinacija.",
    )

    score, numbers, graph_class = min(
        candidates,
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    return (
        numbers,
        score,
        graph_class,
    )


# =============================================================================
# INDEPENDENT GLOBAL MAXIMUM
# =============================================================================
#
# Nezavisna provera ne koristi prethodni MAP algoritam.
#
# Za svaki od šest tipova grana izračunavaju se najbolji
# proizvodi za 0, 1, ..., 7 izabranih grana.
#
# Zatim se proveravaju sve 792 kompozicije.
#
# =============================================================================

def independent_global_maximum(
    weights,
    edges,
    factors,
    tables,
):

    local = np.full(
        (
            N_EDGE_TYPES,
            DRAW_SIZE + 1,
        ),
        -np.inf,
        dtype=np.float64,
    )

    local[:, 0] = 0.0

    for edge in range(N_EDGE_TYPES):

        scores = np.sort(
            np.log(
                weights[edges == edge]
            )
        )[::-1]

        limit = min(
            DRAW_SIZE,
            len(scores),
        )

        if limit > 0:

            local[
                edge,
                1:limit + 1,
            ] = np.cumsum(
                scores[:limit]
            )

    candidate_scores = np.zeros(
        len(tables.compositions),
        dtype=np.float64,
    )

    for edge in range(N_EDGE_TYPES):

        candidate_scores += local[
            edge,
            tables.compositions[:, edge],
        ]

    candidate_scores += np.log(
        factors[tables.classes]
    )

    maximum = float(
        np.max(candidate_scores)
    )

    require(
        np.isfinite(maximum),
        "Nezavisna MAP provera nije pronasla maksimum.",
    )

    return maximum


# =============================================================================
# INDEPENDENT GRAPH NORMALIZATION
# =============================================================================
#
# Alternativni algoritam sa direktnim DP prelazima.
#
# Ne koristi grafovske polinome ni kompozicije.
#
# =============================================================================

def independent_graph_partition(
    weights,
    edges,
    topology,
):

    current = {
        (0, 0, 0): 1.0
    }

    for index in range(len(weights)):

        edge = int(
            edges[index]
        )

        edge_bit = int(
            EDGE_BITS[edge]
        )

        parity_bit = int(
            EDGE_PARITY[edge]
        )

        following = dict(
            current
        )

        for (
            count,
            support,
            parity,
        ), mass in current.items():

            if count >= DRAW_SIZE:
                continue

            key = (
                count + 1,
                support | edge_bit,
                parity ^ parity_bit,
            )

            following[key] = (
                following.get(key, 0.0)
                + mass * weights[index]
            )

        current = following

    partition = np.zeros(
        N_CLASSES,
        dtype=np.float64,
    )

    for (
        count,
        support,
        parity,
    ), mass in current.items():

        if count != DRAW_SIZE:
            continue

        graph_class = int(
            topology[
                support,
                parity,
            ]
        )

        require(
            graph_class >= 0,
            "Neispravna nezavisna grafovska klasa.",
        )

        partition[graph_class] += mass

    return partition


# =============================================================================
# COMBINATION CHECKS
# =============================================================================

def longest_run(numbers):

    if not numbers:
        return 0

    best = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        best = max(
            best,
            current,
        )

    return best


def verify_combination(numbers):

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan opsega.",
    )

    require(
        tuple(sorted(numbers)) == numbers,
        "NEXT nije uredjen.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja.",
    )


def direct_graph_class(
    numbers,
    edges,
    topology,
):

    support = 0
    parity = 0

    for number in numbers:

        edge = int(
            edges[number - 1]
        )

        support |= int(
            EDGE_BITS[edge]
        )

        parity ^= int(
            EDGE_PARITY[edge]
        )

    result = int(
        topology[
            support,
            parity,
        ]
    )

    require(
        result >= 0,
        "Neispravna direktna grafovska klasa.",
    )

    return result


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    geometry,
    quantum_memory,
    graph_memory,
    parameters,
    tables,
):

    source = geometry.source[-1]

    destination = geometry.destination[-1]

    phase_index = geometry.phase_index[-1]

    edges = geometry.edges[-1].copy()

    angles = phase_angles(
        parameters.phase_strength
    )

    # Direktna Qiskit simulacija za svih 39 kandidata.

    scores = np.empty(
        N_NUMBERS,
        dtype=np.float64,
    )

    for index in range(N_NUMBERS):

        u = int(
            source[index]
        )

        v = int(
            destination[index]
        )

        phase = int(
            phase_index[index]
        )

        probabilities = qiskit_transition_probabilities(
            quantum_memory.circuit,
            u,
            angles[phase],
        )

        miss = float(
            probabilities[0, v]
        )

        hit = float(
            probabilities[1, v]
        )

        scores[index] = (
            math.log1p(hit)
            - math.log1p(miss)
        )

    cached = quantum_memory.lookup[
        source,
        destination,
        phase_index,
    ]

    require(
        np.allclose(
            scores,
            cached,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Direktna Qiskit predikcija i memorija se razlikuju.",
    )

    weights = quantum_edge_weights(
        scores,
        parameters.quantum_power,
    )

    factors = graph_factors(
        graph_memory,
        parameters.graph_power,
    )

    # -------------------------------------------------------------------------
    # Dve nezavisne normalizacije.
    # -------------------------------------------------------------------------

    partition = exact_graph_partition(
        weights[None, :],
        edges[None, :],
        tables,
    )[0]

    independent = independent_graph_partition(
        weights,
        edges,
        tables.topology,
    )

    require(
        np.allclose(
            partition,
            independent,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Nezavisne grafovske normalizacije se ne slazu.",
    )

    normalization = float(
        np.dot(
            partition,
            factors,
        )
    )

    require(
        np.isfinite(normalization)
        and normalization > 0.0,
        "Neispravna NEXT normalizacija.",
    )

    graph_probabilities = (
        partition
        * factors
        / normalization
    )

    require(
        abs(
            float(graph_probabilities.sum())
            - 1.0
        ) < 1.0e-10,
        "Eulerova raspodela nije normalizovana.",
    )

    # -------------------------------------------------------------------------
    # Neograničeni maksimum i nezavisna provera.
    # -------------------------------------------------------------------------

    free_numbers, free_score, free_class = (
        exact_global_map(
            weights,
            edges,
            factors,
            tables.topology,
            max_run=DRAW_SIZE,
        )
    )

    independent_score = independent_global_maximum(
        weights,
        edges,
        factors,
        tables,
    )

    require(
        math.isclose(
            free_score,
            independent_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Nezavisna provera Eulerovog maksimuma nije uspela.",
    )

    # -------------------------------------------------------------------------
    # Globalni maksimum uz dogovoreno ograničenje.
    # -------------------------------------------------------------------------

    numbers, score, graph_class = exact_global_map(
        weights,
        edges,
        factors,
        tables.topology,
        max_run=MAX_CONSECUTIVE,
    )

    verify_combination(
        numbers
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    if longest_run(free_numbers) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                free_score,
                score,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "MAP je promenjen bez aktivnog ogranicenja.",
        )

    direct_class = direct_graph_class(
        numbers,
        edges,
        tables.topology,
    )

    require(
        graph_class == direct_class,
        "Pogresna Eulerova klasa NEXT kombinacije.",
    )

    direct_score = (
        sum(
            math.log(
                weights[number - 1]
            )
            for number in numbers
        )
        + math.log(
            factors[graph_class]
        )
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Direktna i MAP log-masa se razlikuju.",
    )

    log_probability = (
        score - math.log(normalization)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    if DETAILS:

        print(
            "Graph probabilities:",
            graph_probabilities,
        )

        print(
            "Graph class:",
            GRAPH_CLASS_NAMES[graph_class],
        )

    return (
        numbers,
        weights,
        edges,
        factors,
        graph_class,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        train_end > 2 * BLOCK_WIDTH,
        "Nedovoljna istorija treninga.",
    )

    require(
        train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return train_end, validation_end


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(
    path,
    tables,
):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    geometry = build_temporal_geometry(
        occupation
    )

    # Svaki red exposure zavisi isključivo od svoje
    # prethodno poznate konfiguracije grana.

    exposure = graph_exposure(
        geometry.edges[:-1],
        tables,
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        geometry,
        occupation,
        train_end,
        validation_end,
        tables,
        exposure,
    )

    # -------------------------------------------------------------------------
    # 2. Nezavisan test sa zaključanim parametrima.
    # -------------------------------------------------------------------------

    test_quantum_memory = fit_quantum_memory(
        geometry,
        occupation,
        validation_end,
        parameters.phase_strength,
    )

    test_graph_memory = fit_graph_memory(
        geometry,
        occupation,
        validation_end,
        tables,
        exposure,
    )

    test_evaluation = prepare_evaluation(
        geometry,
        occupation,
        test_quantum_memory,
        tables,
        validation_end,
        n,
    )

    test_weights = quantum_edge_weights(
        test_evaluation.quantum_scores,
        parameters.quantum_power,
    )

    test_partition = exact_graph_partition(
        test_weights,
        test_evaluation.edges,
        tables,
    )

    test_factors = graph_factors(
        test_graph_memory,
        parameters.graph_power,
    )

    test_nll = joint_nll(
        test_weights,
        test_partition,
        test_factors,
        test_evaluation,
    )

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 3. Završno učenje na celoj istoriji.
    # -------------------------------------------------------------------------

    final_quantum_memory = fit_quantum_memory(
        geometry,
        occupation,
        n,
        parameters.phase_strength,
    )

    final_graph_memory = fit_graph_memory(
        geometry,
        occupation,
        n,
        tables,
        exposure,
    )

    # -------------------------------------------------------------------------
    # 4. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        weights,
        edges,
        factors,
        graph_class,
        log_probability,
        free_numbers,
    ) = predict_next(
        geometry,
        final_quantum_memory,
        final_graph_memory,
        parameters,
        tables,
    )

    signature = np.concatenate(
        (
            final_quantum_memory.transition_probability.reshape(-1),
            final_quantum_memory.phase_moment.real.reshape(-1),
            final_quantum_memory.phase_moment.imag.reshape(-1),
            final_graph_memory.log_enrichment,
        )
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Istorijski prelazi:", n - 1)
        print("Phase strength:", parameters.phase_strength)
        print("Quantum power:", parameters.quantum_power)
        print("Graph power:", parameters.graph_power)
        print("Observed:", final_graph_memory.observed)
        print("Expected:", final_graph_memory.expected)
        print("Euler factors:", factors)
        print("NEXT log P:", log_probability)
        print("Unconstrained MAP:", format_numbers(free_numbers))

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_weights=weights.copy(),
        next_edges=edges.copy(),
        graph_factors=factors.copy(),
        memory_signature=signature,
        history=draws.copy(),
        next_class=graph_class,
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
    )


# =============================================================================
# INTERNAL CHECK: EULER TOPOLOGY
# =============================================================================

def check_euler_topology(tables):

    # Trougao ima zatvoren Eulerov put.

    triangle = (
        (1 << EDGE_INDEX[0, 1])
        | (1 << EDGE_INDEX[1, 2])
        | (1 << EDGE_INDEX[0, 2])
    )

    require(
        tables.topology[triangle, 0] == 0,
        "Eulerov trougao nije prepoznat.",
    )

    # Put 0 -> 1 -> 2 ima dva neparna čvora.

    path = (
        (1 << EDGE_INDEX[0, 1])
        | (1 << EDGE_INDEX[1, 2])
    )

    parity = (
        (1 << 0)
        | (1 << 2)
    )

    require(
        tables.topology[path, parity] == 1,
        "Otvoreni Eulerov put nije prepoznat.",
    )

    # Tri odvojene petlje.

    loops = (
        (1 << EDGE_INDEX[0, 0])
        | (1 << EDGE_INDEX[1, 1])
        | (1 << EDGE_INDEX[2, 2])
    )

    require(
        tables.topology[loops, 0] == 4,
        "Tri odvojene komponente nisu prepoznate.",
    )

    # Dve paralelne grane vraćaju parnost na nulu.

    edge = int(
        EDGE_INDEX[0, 1]
    )

    parity = int(
        EDGE_PARITY[edge]
    )

    require(
        (parity ^ parity) == 0,
        "Pogresna parnost paralelnih grana.",
    )

    require(
        int(
            EDGE_PARITY[
                EDGE_INDEX[1, 1]
            ]
        ) == 0,
        "Petlja je pogresno promenila parnost.",
    )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (60, N_NUMBERS),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    full = build_temporal_geometry(
        occupation
    )

    for cutoff in (
        1,
        5,
        6,
        11,
        12,
        25,
        48,
    ):

        partial = build_temporal_geometry(
            occupation[:cutoff]
        )

        for name in (
            "source",
            "destination",
            "phase_index",
            "edges",
        ):

            require(
                np.array_equal(
                    getattr(partial, name),
                    getattr(full, name)[:cutoff],
                ),
                "Buduci podaci menjaju raniju geometriju.",
            )


# =============================================================================
# INTERNAL CHECK: QISKIT EULER AMPLITUDES
# =============================================================================

def check_quantum_euler():

    probabilities = np.array(
        [
            [
                [0.50, 0.30, 0.20],
                [0.25, 0.50, 0.25],
                [0.30, 0.25, 0.45],
            ],
            [
                [0.40, 0.25, 0.35],
                [0.20, 0.55, 0.25],
                [0.35, 0.15, 0.50],
            ],
        ],
        dtype=np.float64,
    )

    indices = np.arange(
        18,
        dtype=np.float64,
    ).reshape(
        2,
        3,
        3,
    )

    moments = (
        0.65
        * np.exp(
            1j * indices * 0.31
        )
    )

    circuit = build_euler_circuit(
        probabilities,
        moments,
    )

    for source in range(N_VERTICES):

        for theta in (
            0.0,
            0.41,
            -0.85,
            math.pi,
        ):

            actual = qiskit_transition_probabilities(
                circuit,
                source,
                theta,
            )

            expected = (
                probabilities[
                    :,
                    source,
                    :,
                ]
                * 0.5
                * (
                    1.0
                    + np.real(
                        moments[
                            :,
                            source,
                            :,
                        ]
                        * np.exp(-1j * theta)
                    )
                )
            )

            require(
                np.allclose(
                    actual,
                    expected,
                    atol=1.0e-9,
                    rtol=1.0e-9,
                ),
                "Qiskit ne reprodukuje Eulerovu interferenciju.",
            )


# =============================================================================
# INTERNAL CHECK: EXACT ENUMERATION
# =============================================================================

def check_exact_graph_distribution(tables):

    size = 12

    edges = np.array(
        [
            0, 1, 2, 3, 4, 5,
            1, 0, 4, 2, 3, 5,
        ],
        dtype=np.int64,
    )

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    weights = (
        0.30
        + np.sin(
            positions * 0.37 + 0.12
        ) ** 2
        + 0.07 * positions
    )

    factors = np.array(
        [
            1.17,
            0.93,
            1.21,
            0.82,
            1.09,
        ],
        dtype=np.float64,
    )

    partition = exact_graph_partition(
        weights[None, :],
        edges[None, :],
        tables,
    )[0]

    independent = independent_graph_partition(
        weights,
        edges,
        tables.topology,
    )

    brute_partition = np.zeros(
        N_CLASSES,
        dtype=np.float64,
    )

    brute_free = -np.inf
    brute_constrained = -np.inf

    for selected in combinations(
        range(size),
        DRAW_SIZE,
    ):

        numbers = tuple(
            index + 1
            for index in selected
        )

        graph_class = direct_graph_class(
            numbers,
            edges,
            tables.topology,
        )

        mass = math.prod(
            weights[index]
            for index in selected
        )

        brute_partition[
            graph_class
        ] += mass

        score = math.log(
            mass * factors[graph_class]
        )

        brute_free = max(
            brute_free,
            score,
        )

        if longest_run(numbers) <= MAX_CONSECUTIVE:

            brute_constrained = max(
                brute_constrained,
                score,
            )

    require(
        np.allclose(
            partition,
            brute_partition,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Polinomska grafovska particija nije ispravna.",
    )

    require(
        np.allclose(
            independent,
            brute_partition,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Nezavisna grafovska particija nije ispravna.",
    )

    numbers, score, graph_class = exact_global_map(
        weights,
        edges,
        factors,
        tables.topology,
    )

    require(
        math.isclose(
            score,
            brute_constrained,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ograniceni Euler MAP nije ispravan.",
    )

    free_score = independent_global_maximum(
        weights,
        edges,
        factors,
        tables,
    )

    require(
        math.isclose(
            free_score,
            brute_free,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Neograniceni Euler MAP nije ispravan.",
    )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases(tables):

    weights = np.ones(
        (1, N_NUMBERS),
        dtype=np.float64,
    )

    edges = np.zeros(
        (1, N_NUMBERS),
        dtype=np.int64,
    )

    partition = exact_graph_partition(
        weights,
        edges,
        tables,
    )[0]

    expected = float(
        math.comb(
            N_NUMBERS,
            DRAW_SIZE,
        )
    )

    require(
        math.isclose(
            partition[0],
            expected,
            rel_tol=1.0e-12,
            abs_tol=1.0e-8,
        ),
        "Pogresna masa sedam petlji.",
    )

    require(
        np.all(
            partition[1:] == 0.0
        ),
        "Pojavila se nemoguca Eulerova klasa.",
    )

    factors = np.ones(
        N_CLASSES,
        dtype=np.float64,
    )

    numbers, score, graph_class = exact_global_map(
        weights[0],
        edges[0],
        factors,
        tables.topology,
    )

    verify_combination(
        numbers
    )

    require(
        graph_class == 0,
        "Pogresna klasa u granicnom slucaju.",
    )

    require(
        abs(score) < 1.0e-12,
        "Pogresna granicna log-masa.",
    )


def run_internal_checks(tables):

    check_euler_topology(
        tables
    )

    check_temporal_causality()

    check_quantum_euler()

    check_exact_graph_distribution(
        tables
    )

    check_boundary_cases(
        tables
    )


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        memory_difference = float(
            np.max(
                np.abs(
                    first.memory_signature
                    - second.memory_signature
                )
            )
        )

        weight_difference = float(
            np.max(
                np.abs(
                    first.next_weights
                    - second.next_weights
                )
            )
        )

        factor_difference = float(
            np.max(
                np.abs(
                    first.graph_factors
                    - second.graph_factors
                )
            )
        )

        same_edges = np.array_equal(
            first.next_edges,
            second.next_edges,
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            memory_difference < 1.0e-11
            and weight_difference < 1.0e-11
            and factor_difference < 1.0e-11
            and same_edges
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju kvantne memorije.")

        elif (
            weight_difference < 1.0e-11
            and factor_difference < 1.0e-11
            and same_edges
        ):

            print("Razlicite memorije daju iste izlazne mase.")

        else:

            print("Razlicite kvantne ili grafovske mase.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Memory difference:",
                memory_difference,
            )

            print(
                "Weight difference:",
                weight_difference,
            )

            print(
                "Graph factor difference:",
                factor_difference,
            )

            print(
                "Same edges:",
                same_edges,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Euler Seven Bridges V1")
    print("Qiskit 6 Qubits | Euler Phase Interference")
    print("Dynamic Multigraph | Seven-Edge Joint Distribution")
    print("792 Graph Compositions | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    tables = build_graph_tables()

    run_internal_checks(
        tables
    )

    results = []

    for path in FILES:

        result = process_file(
            path,
            tables,
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Euler Seven Bridges V1
Qiskit 6 Qubits | Euler Phase Interference
Dynamic Multigraph | Seven-Edge Joint Distribution
792 Graph Compositions | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54862145
TEST       | NLL 16.54845723
NEXT       | 03 19 21 23 28 30 34

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54872099
TEST       | NLL 16.54853103
NEXT       | 10 16 19 20 23 25 27

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54877350
TEST       | NLL 16.54897346
NEXT       | 09 10 13 15 16 18 28

==================================================================
"""



"""
Sedam mostova Kenigsberga i Eulerovi putevi.

Za moj NEXT:
- Svaki od 39 brojeva predstavlja jednu granu dinamičkog grafa.
- Čvorovi predstavljaju istorijska stanja pojavljivanja.
- Kvantna evolucija uči amplitudu prelaska između stanja.
- Eulerova formula \(e^{i\theta}=\cos\theta+i\sin\theta\) određuje faznu interferenciju puteva.
- Sedmorka se posmatra kao podgraf sa sedam različitih grana.
- Povezanost i parnost stepena čvorova učestvuju u zajedničkoj raspodeli.
Neću unapred zahtevati postojanje Eulerovog puta. Istorija odredjuje koliko je takva struktura korisna.


Kvantno prediktivno jezgro sa Qiskit amplitudama, bez klasičnog ML-a.


Kako da povezanost i parnost čvorova utiču na verovatnoću cele sedmorke, uz dozvoljene ponovljene grane između istih čvorova.


- Sedam brojeva predstavljaju sedam grana dinamičkog multigrafa.
- Qiskit sa 6 kubita uči usmerene istorijske prelaze.
- Eulerova kompleksna eksponencijalna funkcija određuje relativne faze.
- Povezanost grafa i broj čvorova neparnog stepena utiču na zajedničku raspodelu.
- Egzaktna normalizacija i globalni MAP.

Model ne zahteva da svaka predviđena kombinacija ima Eulerov put. 
Njegov značaj određuje istorija svakog CSV-a zasebno.


Promena samo jednog broja može promeniti povezanost celog grafa, parnost čvorova i verovatnoću kompletne sedmorke.

Qiskit direktno izračunava prediktivne amplitude svih 39 kandidata. 
Klasični deo procenjuje istorijske parametre kvantne memorije, grafovske faktore i egzaktni maksimum. 

Ugrađene su provere kvantne interferencije, istorijske kauzalnosti, Eulerove topologije, dve nezavisne normalizacije i maksimuma potpunom enumeracijom manjeg prostora.
"""

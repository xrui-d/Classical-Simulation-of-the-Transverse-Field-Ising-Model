import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh  # Hermitian eigendecomposition


# 1. Basic single-qubit matrices
I2 = np.eye(2, dtype=complex)
X  = np.array([[0, 1],
               [1, 0]], dtype=complex)
Z  = np.array([[1, 0],
               [0, -1]], dtype=complex)

# 2. Tensor product utilities
def kron_all(mats):
    """Kronecker product of a list of matrices, left-to-right."""
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def op_on_site(single_op, site, N):
    """
    Build operator that acts with 'single_op' on qubit 'site' (0-indexed),
    identity elsewhere: I⊗...⊗single_op⊗...⊗I
    """
    mats = []
    for i in range(N):
        mats.append(single_op if i == site else I2)
    return kron_all(mats)

# 3. Build TFIM Hamiltonian
def build_tfim_hamiltonian(N, J, h, boundary="open"):
    """
    H = -J * sum_{i} Z_i Z_{i+1} - h * sum_i X_i
    boundary: "open" or "periodic"
    """
    dim = 2**N
    H = np.zeros((dim, dim), dtype=complex)

    # -h sum_i X_i
    for i in range(N):
        H += -h * op_on_site(X, i, N)

    # -J sum_i Z_i Z_{i+1}
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be 'open' or 'periodic'")

    max_i = N - 1 if boundary == "open" else N
    for i in range(max_i):
        j = (i + 1) % N
        Zi = op_on_site(Z, i, N)
        Zj = op_on_site(Z, j, N)
        H += -J * (Zi @ Zj)

    return H

# 4. Build initial states
def basis_state(N, bitstring):
    """
    Computational basis state |bitstring>, e.g. '0101'
    Returns a length-2^N complex vector (column).
    """
    if len(bitstring) != N or any(c not in "01" for c in bitstring):
        raise ValueError("bitstring must be length N and contain only '0'/'1'")

    idx = int(bitstring, 2)  # binary -> integer
    psi = np.zeros((2**N,), dtype=complex)
    psi[idx] = 1.0 + 0.0j
    return psi

def normalise(psi):
    """Return normalised state vector."""
    norm = np.linalg.norm(psi)
    if norm == 0:
        raise ValueError("Cannot normalise the zero vector.")
    return psi / norm


def plus_state_single():
    """|+> = (|0> + |1>)/sqrt(2)."""
    return np.array([1, 1], dtype=complex) / np.sqrt(2)


def product_state(single_qubit_states):
    """
    Build an N-qubit product state from a list of N single-qubit state vectors.
    Each single-qubit state is length-2 vector.
    """
    psi = single_qubit_states[0].astype(complex)
    for v in single_qubit_states[1:]:
        psi = np.kron(psi, v.astype(complex))
    return normalise(psi)

# 5. Time evolution via diagonalisation
def diagonalise_hamiltonian(H):
    """
    For Hermitian H: H = V diag(E) V^†
    Returns eigenvalues E (real) and eigenvectors V (columns).
    """
    E, V = eigh(H)  # E sorted ascending, V columns
    return E, V


def evolve_state(E, V, psi0, t):
    """
    psi(t) = V * diag(exp(-i E t)) * V^† * psi0
    Steps:
      a = V^† psi0
      a_t = a * exp(-i E t)
      psi_t = V a_t
    """
    a = V.conj().T @ psi0
    phase = np.exp(-1j * E * t)
    a_t = a * phase
    psi_t = V @ a_t
    return psi_t


# 6. Measurements: probabilities and magnetisation
def prob_of_bitstring(psi, bitstring):
    """P(bitstring) = |<bitstring|psi>|^2 in computational basis."""
    idx = int(bitstring, 2)
    return float(np.abs(psi[idx])**2)


def build_sigma_z_i(N, i):
    """Return matrix for sigma^z acting on qubit i."""
    return op_on_site(Z, i, N)


def expval(psi, O):
    """<O> = psi^† O psi (real for Hermitian O)."""
    return float(np.real(np.vdot(psi, O @ psi)))


def magnetisation_z(psi, sigmaz_ops):
    """Mz = (1/N) sum_i <sigma^z_i>."""
    N = len(sigmaz_ops)
    return sum(expval(psi, op) for op in sigmaz_ops) / N

# 7. main script
def main():
    N = 8 # number of qubits
    J = 1         # coupling
    h = 1         # transverse field
    boundary = "periodic" # can be open or periodic

    # Time grid
    t_max = 100.0
    num_t = 500
    ts = np.linspace(0.0, t_max, num_t)

    # Initial condition examples:
    # (A) basis state, e.g. |000>
    psi0 = basis_state(N, "0"*N)

    # (B) Neel state for N even (example for N=4 would be '0101'):
    # psi0 = basis_state(N, "010" if N==3 else "0101")

    # (C) all-plus product state |+>^{⊗N}
    # psi0 = product_state([plus_state_single() for _ in range(N)])

    psi0 = normalise(psi0)

    # Build Hamiltonian
    H = build_tfim_hamiltonian(N, J, h, boundary=boundary)

    # Diagonalise once
    E, V = diagonalise_hamiltonian(H)

    # Prebuild sigma_z operators for magnetisation
    sigmaz_ops = [build_sigma_z_i(N, i) for i in range(N)]

    # Choose which basis state probability to track (example: |000>)
    track_state = "0"*N

    probs = []
    mzs = []

    for t in ts:
        psi_t = evolve_state(E, V, psi0, t)
        probs.append(prob_of_bitstring(psi_t, track_state))
        mzs.append(magnetisation_z(psi_t, sigmaz_ops))

    # Plot results
    plt.figure()
    plt.plot(ts, probs)
    plt.xlabel("t")
    plt.ylabel(f"P(|{track_state}>)")
    plt.title(f"TFIM: Probability of |{track_state}> (N={N}, J={J}, h={h})")

    plt.figure()
    plt.plot(ts, mzs)
    plt.xlabel("t")
    plt.ylabel("Mz(t)")
    plt.title(f"TFIM: Magnetisation Mz(t) (N={N}, J={J}, h={h})")

    plt.show()


if __name__ == "__main__":
    main()

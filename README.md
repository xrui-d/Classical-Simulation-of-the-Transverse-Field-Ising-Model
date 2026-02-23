# Classical-Simulation-of-the-Transverse-Field-Ising-Model

## Methodology

The Hamiltonian is constructed using tensor product representations of Pauli operators:

$$
I \otimes \cdots \otimes \sigma \otimes \cdots \otimes I
$$

Exact diagonalisation is used to compute the time evolution:

$$
H = V \, \mathrm{diag}(E) \, V^\dagger
$$

$$
|\psi(t)\rangle = V e^{-iEt} V^\dagger |\psi(0)\rangle
$$

Physical observables are evaluated, including:

- Probability of computational basis states:
  
$$
P(b) = |\langle b | \psi(t) \rangle|^2
$$

- Longitudinal magnetisation:

$$
M_z(t) = \frac{1}{N} \sum_i \langle \sigma_i^z \rangle
$$

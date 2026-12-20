r"""The problem, its instances, and how a solution is evaluated.

A radar transmits a pulse of N complex samples x_n. Its power amplifier runs in saturation, so every sample
has modulus one and only the phases can be designed. The band is shared with other emitters. Emitter i is a
burst that is localized in time and frequency (a long tone, a short burst, or a chirp),

    c_i[n] = a_i exp(-((n - tau_i) / L_i)^2 / 2) exp(2 pi i (f_i n + beta_i n^2 / 2)),

and |c_i^H x|^2 is the energy that the pulse puts on it. Optionally there are also wanted signals
s_j[n] = b_j exp(2 pi i (g_j n + eta_j n^2 / 2)) that the pulse should correlate with. The design problem is

    minimize   f(x) = (1/N) ( sum_i |c_i^H x|^2 - sum_j |s_j^H x|^2 ) = (1/N) x^H A x
    subject to |x_n| = 1,  n = 0, ..., N-1,

with A = sum_i c_i c_i^H - sum_j s_j s_j^H Hermitian (indefinite when there are wanted signals). The
interference is scaled so that sum_i ||c_i||^2 = N, hence a pulse with random phases has f close to 1.
The classical linear chirp x0[n] = exp(i pi n^2 / N) is given as a reference starting point.

Every solver in this repository has the signature

    solve(problem, time_limit) -> x        (a complex vector of length N)

and may use problem.A, problem.N and problem.x0. The returned x is projected onto |x_n| = 1 before it is
scored, so it only has to have the right length and finite entries.
"""
import json
from dataclasses import dataclass, field

import numpy as np

# Scenarios used in the benchmark. All parameters are drawn at random from the ranges below.
#   N: pulse length, K: interference sources, J: wanted signals,
#   wanted_energy: ||s_j||^2 of each wanted signal (the interference has total energy N).
SCENARIOS = {
    "small":          dict(N=64,   K=16,   J=1,  wanted_energy=4.0),     # short pulse, one wanted signal
    "crowded":        dict(N=2048, K=4096, J=0,  wanted_energy=0.0),     # crowded band
    "crowded_wanted": dict(N=2048, K=4096, J=16, wanted_energy=0.035),   # crowded band + wanted signals
    "long":           dict(N=4096, K=8192, J=0,  wanted_energy=0.0),     # long pulse, crowded band
}


@dataclass
class Instance:
    """One problem instance. A is built from the source parameters when the instance is created."""
    N: int
    sources: dict                    # freq, tau, width, chirp, amp (K each)
    wanted: dict                     # freq, chirp, amp (J each)
    name: str = ""
    A: np.ndarray = field(init=False, repr=False)
    x0: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        n = np.arange(self.N, dtype=float)
        A = np.zeros((self.N, self.N), dtype=complex)
        for C in _source_blocks(self.N, self.sources):
            A += C @ C.conj().T
        if len(self.wanted["freq"]):
            S = self.wanted["amp"][None, :] * np.exp(2j * np.pi * (
                n[:, None] * self.wanted["freq"][None, :] + 0.5 * self.wanted["chirp"][None, :] * n[:, None] ** 2))
            A -= S @ S.conj().T
        self.A = (A + A.conj().T) / 2
        self.x0 = np.exp(1j * np.pi * n * n / self.N)

    @property
    def K(self):
        return len(self.sources["freq"])

    @property
    def J(self):
        return len(self.wanted["freq"])

    def save(self, path):
        arrays = {f"source_{k}": v for k, v in self.sources.items()}
        arrays.update({f"wanted_{k}": v for k, v in self.wanted.items()})
        np.savez_compressed(path, meta=np.array(json.dumps({"N": self.N, "name": self.name})), **arrays)


def _source_blocks(N, src, block=512):
    """Yields the vectors c_i as columns of N x block matrices (blocks keep the memory small for large N)."""
    n = np.arange(N, dtype=float)[:, None]
    for k in range(0, len(src["freq"]), block):
        s = slice(k, k + block)
        t = (n - src["tau"][None, s]) / src["width"][None, s]
        yield src["amp"][None, s] * np.exp(-0.5 * t * t) * np.exp(
            2j * np.pi * (n * src["freq"][None, s] + 0.5 * src["chirp"][None, s] * n * n))


def generate(scenario, seed=0):
    """A random instance of one of the SCENARIOS (reproducible from the seed)."""
    cfg = SCENARIOS[scenario]
    N, K, J = cfg["N"], cfg["K"], cfg["J"]
    rng = np.random.default_rng([seed, list(SCENARIOS).index(scenario)])
    max_chirp = 1.0 / (2 * N)                         # at most half the band swept over the pulse
    chirped = rng.random(K) < 0.5                     # half of the sources are chirps, the rest are tones
    sources = dict(
        freq=rng.uniform(-0.5, 0.5, K),                                     # cycles per sample
        tau=rng.uniform(0, N, K),                                           # centre in time
        width=np.exp(rng.uniform(np.log(4), np.log(2 * N), K)),             # from short bursts to long tones
        chirp=np.where(chirped, rng.uniform(-max_chirp, max_chirp, K), 0.0),
        amp=np.exp(rng.uniform(np.log(1.0), np.log(30.0), K)),              # strengths over ~30 dB of power
    )
    # scale the amplitudes so that the total interference energy is N
    n = np.arange(N, dtype=float)[:, None]
    energy = np.sum(np.exp(-(((n - sources["tau"]) / sources["width"]) ** 2)), axis=0) * sources["amp"] ** 2
    sources["amp"] = sources["amp"] * np.sqrt(N / energy.sum())
    wanted = dict(
        freq=rng.uniform(-0.3, 0.25, J),
        chirp=rng.uniform(-max_chirp, max_chirp, J),
        amp=np.full(J, np.sqrt(cfg["wanted_energy"] / N)),
    )
    return Instance(N, sources, wanted, name=f"{scenario}_{seed}")


def load(path):
    """An instance saved with Instance.save."""
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        sources = {k[len("source_"):]: d[k] for k in d.files if k.startswith("source_")}
        wanted = {k[len("wanted_"):]: d[k] for k in d.files if k.startswith("wanted_")}
    return Instance(meta["N"], sources, wanted, name=meta.get("name", ""))


def project(x, N=None):
    """Projection onto |x_n| = 1: every entry keeps its phase (an entry equal to 0 becomes 1)."""
    if hasattr(x, "detach"):                          # a PyTorch tensor
        x = x.detach().cpu().numpy()
    x = np.array(x, dtype=complex).ravel()
    if (N is not None and x.shape != (N,)) or not np.all(np.isfinite(x)):
        raise ValueError(f"x must be a finite complex vector of length {N}")
    r = np.abs(x)
    return np.where(r > 0, x / np.where(r > 0, r, 1.0), 1.0 + 0j)


def objective(x, problem):
    """f(x) = (1/N) x^H A x of the projected x."""
    x = project(x, problem.N)
    return float(np.real(np.vdot(x, problem.A @ x))) / problem.N

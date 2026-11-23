"""Writing PLINK .bed/.bim/.fam filesets (used by the simulations and when an external
program such as GEMMA's BSLMM has to be given a fileset)."""
import numpy as np


def pack(codes):
    """(m, n) array of 2-bit PLINK codes -> (m, ceil(n/4)) bytes."""
    m, n = codes.shape
    pad = (-n) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros((m, pad), dtype=np.uint8)], axis=1)
    c = codes.reshape(m, -1, 4)
    return (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)


def unpack(packed, n):
    """(m, bps) bytes -> (m, n) 2-bit codes."""
    m = packed.shape[0]
    out = np.empty((m, packed.shape[1], 4), dtype=np.uint8)
    for k in range(4):
        out[:, :, k] = (packed >> (2 * k)) & 3
    return out.reshape(m, -1)[:, :n]


def dosage_to_codes(G):
    """A1 dosages (2, 1, 0; anything else = missing) -> PLINK codes (00, 10, 11; 01)."""
    codes = np.ones(G.shape, dtype=np.uint8)
    codes[G == 2] = 0
    codes[G == 1] = 2
    codes[G == 0] = 3
    return codes


def write_packed(prefix, packed, bim, fam):
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 1]))
        f.write(np.ascontiguousarray(packed).tobytes())
    bim.to_csv(prefix + '.bim', sep='\t', header=False, index=False)
    fam.to_csv(prefix + '.fam', sep=' ', header=False, index=False)


def write_bed(prefix, G, bim, fam):
    """G: (m SNPs, n individuals) A1 dosages, missing = -1 / NaN."""
    write_packed(prefix, pack(dosage_to_codes(np.asarray(G))), bim, fam)

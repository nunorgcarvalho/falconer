"""Ages across runs: learned, realized and oracle age parameters of several `check_pairs.py`
reports in one figure (for example the default and the 'forward' birth-year methods).

    python ped_impute/sim/plot_ages.py OUT.png LABEL=report.json [LABEL=report.json ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from falconer.ped_impute import plots as PL    # noqa: E402


def main(argv):
    out, runs = argv[0], argv[1:]
    designs = {}
    for r in runs:
        label, path = r.split('=', 1)
        for d, v in json.load(open(path))['designs'].items():
            designs['%s\n%s' % (label, d.replace('sparse_', ''))] = v
    fig = PL.fig_ages(designs)
    fig.savefig(out)


if __name__ == '__main__':
    main(sys.argv[1:])

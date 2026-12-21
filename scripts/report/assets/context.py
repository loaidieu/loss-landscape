"""The Assets object that the report builder passes around: where to write, how to load
results, and the LaTeX number macros (\\newcommand{\\name}{value}) collected so far.
"""
from landscape import hessian
from landscape.paths import RESULTS_DIR
from landscape.results import load_result

PENDING = r"\pending{}"


class Assets:
    def __init__(self, out_dir, mlp="mnist", tfm="transformer"):
        self.mlp = mlp  # results/<mlp>/ has the MLP results
        self.tfm = tfm  # results/<tfm>/ has the transformer results
        self.out_dir = out_dir
        self.fig_dir = out_dir / "figures"
        self.gen_dir = out_dir / "generated"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.gen_dir.mkdir(parents=True, exist_ok=True)
        self.macros = {}
        self.missing = []

    def load(self, rel, need_current_curvature=False):
        # (meta, arrays) of results/<rel>, or (None, None) if it is missing or out of date
        path = RESULTS_DIR / rel
        if not path.exists():
            self.missing.append(f"results/{rel}")
            return None, None
        meta, arrays = load_result(path)
        if need_current_curvature and not hessian.is_current(meta):
            self.missing.append(f"results/{rel} (made with the old curvature step, rerun it)")
            return None, None
        return meta, arrays

    def latest(self, rel_dir, pattern):
        # path (relative to results/) of the last file matching pattern, e.g. the finest grid
        folder = RESULTS_DIR / rel_dir
        hits = sorted(folder.glob(pattern)) if folder.exists() else []
        if not hits:
            return f"{rel_dir}/{pattern}"
        return str(hits[-1].relative_to(RESULTS_DIR))

    def number(self, name, value, fmt="{:.3g}"):
        # define \<name> as the formatted value (or \pending{} if value is None)
        self.macros[name] = PENDING if value is None else fmt.format(value)

    def text(self, name, text):
        self.macros[name] = text

    def write_numbers(self):
        lines = [r"\providecommand{\pending}{\textcolor{red}{\textbf{[pending]}}}"]
        for name, value in sorted(self.macros.items()):
            lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        (self.gen_dir / "numbers.tex").write_text("\n".join(lines) + "\n")

    def write_table(self, filename, content):
        (self.gen_dir / filename).write_text(content)

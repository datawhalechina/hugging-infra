"""Execute only the eight lesson notebooks, each in a fresh kernel."""
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

from utils import PROJECT
from utils.course_protocol import write
from utils.settings import RESULTS


def execute():
    import nbformat
    from nbclient import NotebookClient

    lessons = sorted(PROJECT.glob("0[0-7]_*.ipynb"))
    if [p.name[:2] for p in lessons] != [f"{i:02}" for i in range(8)]:
        raise ValueError("Expected chapters 00 to 07 exactly once")
    RESULTS.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="notebooks-", dir=RESULTS))
    print("Outputs:", folder, flush=True)
    summary = []
    for path in lessons:
        start = time.monotonic()
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        status = {"file": path.name, "passed": False}
        try:
            client = NotebookClient(nb, timeout=1000, kernel_name="python3", allow_errors=False)
            manager = client.create_kernel_manager()
            manager.kernel_spec.argv[0] = sys.executable
            client.km = manager
            client.execute(cwd=str(PROJECT))
            cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
            checks = sum("check" in c.metadata.get("tags", []) for c in cells)
            if checks != 2 or any(c.execution_count is None or any(
                    o.output_type == "error" for o in c.outputs) for c in cells):
                raise RuntimeError("Missing checks or incomplete execution")
            status.update(passed=True, checks=checks, cells=len(cells))
        except Exception as exc:
            status["failure"] = str(exc)[-1500:]
        nbformat.write(nb, folder / path.name)
        status["seconds"] = round(time.monotonic() - start, 2)
        summary.append(status)
        write(folder / "summary.json", summary)
        print(status, flush=True)
    if not all(s["passed"] for s in summary):
        raise RuntimeError(f"Failed notebook(s): {folder}")
    return dict(passed=len(summary), checks=sum(s["checks"] for s in summary), path=str(folder))

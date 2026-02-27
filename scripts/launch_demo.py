#!/usr/bin/env python3
"""
Launch Streamlit demos (POS/NER demo or Dashboard).
"""
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))


@click.command()
@click.option("--app", default="dashboard", type=click.Choice(["dashboard", "pos_ner"]),
              help="Which demo to launch")
@click.option("--port", default=8501, help="Streamlit port")
def main(app: str, port: int):
    """Launch Streamlit demo apps."""
    import subprocess

    if app == "dashboard":
        module = "dashboard.py"
    else:
        module = "src/tools/pos_ner_demo.py"

    print(f"═══ Launching {app} demo on port {port} ═══")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", module,
        "--server.port", str(port),
        "--server.headless", "true",
    ])


if __name__ == "__main__":
    main()

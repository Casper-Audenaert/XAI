# Build the .ipynb from nb_src.py (cells split on "# %%") and optionally execute it.
import sys, re, nbformat, os
from nbclient import NotebookClient
src = open("nb_src.py", encoding="utf-8").read()
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:]).strip()
        cells.append(nbformat.v4.new_markdown_cell(body))
    else:
        cells.append(nbformat.v4.new_code_cell(chunk.split("\n", 1)[1].strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                     "accelerator": "GPU", "colab": {"provenance": []}})
out, run_dir = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
if run_dir:
    os.makedirs(run_dir, exist_ok=True)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": run_dir}}).execute()
nbformat.write(nb, out)
print("wrote", out)

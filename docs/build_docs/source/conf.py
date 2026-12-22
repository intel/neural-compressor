# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import datetime
import os
import sys

sys.path.insert(0, os.path.abspath("../../neural_compressor/"))
import version as ver

version = ver.__version__
release = version

with open("version.txt", "w") as f:
    f.write(version)

repo_url = "https://github.com/intel/neural-compressor/blob/v{}".format(version)

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Intel® Neural Compressor"
copyright = f"2022-{datetime.date.today().year}, Intel® Neural Compressor, Intel"
author = "Intel® Neural Compressor developers"


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinx.ext.coverage",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.githubpages",
    "sphinx.ext.linkcode",
    "sphinxcontrib.jquery",
]

autoapi_dirs = ["../../neural_compressor"]
autoapi_root = "autoapi"
autoapi_keep_files = True
autoapi_add_toctree_entry = False
autosummary_generate = True
autoapi_options = ["members", "show-module-summary"]
# Only document the user-facing modules; internal implementations are skipped.
autoapi_ignore = [
    "*/_[!_]*",
    "*/torch/algorithms/fp8_quant/*",
    "*/torch/algorithms/fake_quant/plugins/*",
    "*/torch/algorithms/fake_quant/triton_kernels.py",
    "*/torch/algorithms/mixed_low_precision/*",
]

myst_enable_extensions = ["colon_fence", "dollarmath", "html_image"]
myst_heading_anchors = 4

templates_path = ["_templates"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

# The master toctree document.
master_doc = "index"

# docs/build_docs is copied together with docs/source, but it is not part of the documentation.
exclude_patterns = ["docs/build_docs"]

pygments_style = "sphinx"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'alabaster'
html_theme = "sphinx_rtd_theme"

html_static_path = ["_static"]
templates_path = ["_templates"]


def skip_util_classes(app, what, name, obj, skip, options):
    if what == "property" or what == "method":
        skip = True
    return skip


def setup(app):
    app.add_css_file("custom.css")
    app.connect("autoapi-skip-member", skip_util_classes)


def linkcode_resolve(domain, info):
    if domain != "py":
        return None
    if not info["module"]:
        return None
    filename = info["module"].replace(".", "/")
    return "{}/{}.py".format(repo_url, filename)

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
import datetime
import re
sys.path.append(os.path.abspath("./_ext"))
sys.path.insert(0, os.path.abspath('.'))


# -- Project information -----------------------------------------------------
# The master toctree document.
master_doc = "index"

project = 'Kokkos'
copyright = f'{datetime.datetime.now().year}, Contributors to the Kokkos project. Documentation under CC BY 4.0; code samples under Apache 2.0 with LLVM Exceptions'
author = 'lots of people'

# The full version, including alpha/beta/rc tags
# release = '3.5.0'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ["myst_parser",
              "sphinx.ext.autodoc",
              "sphinx.ext.graphviz",
              "sphinx.ext.viewcode",
              "sphinx.ext.intersphinx",
              "sphinx_copybutton",
              "sphinx_design",
              "sphinxcontrib.googleanalytics"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "default"
pygments_dark_style = "monokai"

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'furo'
html_favicon = 'kokkos-favicon.png'
html_title = 'Kokkos Core Documentation'
html_logo = 'kokkos.svg'

# CC BY 4.0 badge shown in the footer, inlined because footer_icons takes raw
# HTML and a relative image path would break on pages in subdirectories.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_static', 'cc-by.svg'),
          encoding='utf-8') as f:
    _cc_by_svg = f.read()
_cc_by_svg = re.sub(r'<\?xml.*?\?>|<!--.*?-->|<metadata.*?</metadata>|<sodipodi:namedview.*?/>', '', _cc_by_svg,
                    flags=re.DOTALL)
_cc_by_svg = re.sub(r'\s(width|height)="[^"]*"', '', _cc_by_svg, count=2)
_cc_by_svg = _cc_by_svg.replace('<svg', '<svg viewBox="0 0 120 42"', 1)

html_theme_options = {
    "footer_icons": [
        {
            "name": "Creative Commons Attribution 4.0 International License",
            "url": "https://creativecommons.org/licenses/by/4.0/",
            "html": _cc_by_svg,
            "class": "license-badge",
        },
    ],
    "announcement": "Kokkos User Group 2027 (Montr&eacute;al, April 15&ndash;16): <a href='https://kokkos.org/community/events/2027-04-14-kokkos-user-group-meeting/'>submit your talk</a> by January 17!",
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['.']

html_css_files = ['hacks.css', 'language-switcher.css']

# Language switcher in the sidebar (see _templates/sidebar/language-switcher.html).
# Each translation is built from its own branch and hosted at its own URL; the
# switcher keeps the current page when moving between them. The entry whose
# code matches Sphinx's `language` setting (default "en") is shown as selected.
html_context = {
    "languages": [
        {"code": "en", "name": "English", "url": "https://kokkos.org/kokkos-core-wiki/"},
        {"code": "ja", "name": "Japanese", "url": "https://riken-rccs.github.io/kokkos-core-wiki/"},
    ],
}

html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/language-switcher.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/ethical-ads.html",
        "sidebar/scroll-end.html",
        "sidebar/variant-selector.html",
    ]
}

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

googleanalytics_id = 'G-33GFEQPTMT'

myst_heading_anchors = 4

myst_enable_extensions = [
    "dollarmath",
    "amsmath"
    ]
# need to figure out why this does not work
# rst_prolog = """
# .. include:: special.rst
# """

cpp_id_attributes = [
    'KOKKOS_FUNCTION',
    'KOKKOS_INLINE_FUNCTION',
    'KOKKOS_FORCEINLINE_FUNCTION',
    'KOKKOS_DEFAULTED_FUNCTION',
    'KOKKOS_RELOCATABLE_FUNCTION',
    'KOKKOS_DEDUCTION_GUIDE'
]

rst_prolog = """
.. role:: cpp(code)
   :language: cpp
"""

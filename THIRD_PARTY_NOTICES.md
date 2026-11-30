# Source provenance and third-party notices

The listed source origins are the earliest identifiable copies in the retained Paper 01 workspace. The audit, revision and refinement records document AI-assisted development, workflow checks and plotting support. They do not provide a complete line-by-line contributor or rights record. David Kofi Peprah authorized release of eligible original code and cleared aggregate artifacts. The scoped MIT grant covers only source code he is entitled to license.

| Release executable | Earliest identifiable source and development history |
| --- | --- |
| `workflow/composition.py` | Extracts the chemistry fields, normalization, transitive grouping and scoring helpers from `audit/scripts/audit.py`, developed during the Paper 01 audit. The helpers use NumPy and scikit-learn. The underlying algorithms and metrics are standard methods. |
| `workflow/validate.py` | From `revision/scripts/validate.py`. AI-assisted revision code for grouped nested validation, LASSO/Elastic Net model selection and paired uncertainty. The release adaptation imports the audit helpers through `composition.py`. |
| `workflow/stability.py` | From `revision/scripts/stability.py`. AI-assisted revision code for grouped subsampling and matching the number of active terms. |
| `workflow/match_sensitivity.py` | From `revision/scripts/match_sensitivity.py`. AI-assisted revision code for exact sparsity-match summaries. |
| `workflow/figures.py` | From `revision/scripts/figures.py`. AI-assisted revision plotting code. The release copy omits the H1 historical replay plot and the observation-level diagnostics. |
| `workflow/analyze.py` | From `final-refinement/scripts/analyze.py`. AI-assisted code for expanded penalty searches and weighted scoring. The release adaptation changes imports and paths. |
| `workflow/check_tolerance.py` | From `final-refinement/scripts/check_tolerance.py`. AI-assisted solver-tolerance check. |
| `workflow/summarize.py` | From `final-refinement/scripts/summarize.py`. AI-assisted code for aggregate comparisons and plots. |
| `workflow/render_main.py` | Added during release preparation with Codex assistance. Calls the existing plot functions on staged aggregate tables. |
| `reproduce_authorized.sh` | Added during release preparation with Codex assistance. Orchestrates the revised stages, checks the input hash and requires a private output directory. The historical replay is outside this wrapper. |
| `tests/test_reproducibility.py` | Added during release preparation with Codex assistance. Uses synthetic inputs and frozen aggregate artifacts. |

The historical notebook, replay driver, H1 plot and source table, raw data, and observation-level files stay in the private research archive. A normalized source-line comparison against the archived notebook found short matches consisting of ordinary imports and setup or plotting idioms. No substantial contiguous notebook excerpt was identified in the release Python files by that comparison. This check does not prove authorship or legal clearance. Any source block for which entitlement cannot be confirmed should be removed or replaced by an independent implementation from the documented equations, grouping rules and validation protocol. Any replacement must preserve the frozen archive and be validated separately before release.

## External packages and embedded font

The Python dependencies are installed separately according to `requirements.txt`. The source tree imports their public APIs and bundles no package distributions. The following license families are recorded in the inspected installed package metadata. Distribution-specific and bundled-component notices remain with each dependency.

| Dependency | License family |
| --- | --- |
| NumPy, pandas, SciPy, scikit-learn, joblib, IPython | BSD-family |
| Matplotlib | Matplotlib project licence, PSF-style |
| Pillow | HPND |

The PDF plots embed subsets of DejaVu Sans. The notice below is reproduced from the Matplotlib installation's `mpl-data/fonts/ttf/LICENSE_DEJAVU`. The embedded font remains subject to its own terms.

## DejaVu font notice

Fonts are (c) Bitstream (see below). DejaVu changes are in public domain.
Glyphs imported from Arev fonts are (c) Tavmjong Bah (see below)

Bitstream Vera Fonts Copyright
------------------------------

Copyright (c) 2003 by Bitstream, Inc. All Rights Reserved. Bitstream Vera is
a trademark of Bitstream, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of the fonts accompanying this license ("Fonts") and associated
documentation files (the "Font Software"), to reproduce and distribute the
Font Software, including without limitation the rights to use, copy, merge,
publish, distribute, and/or sell copies of the Font Software, and to permit
persons to whom the Font Software is furnished to do so, subject to the
following conditions:

The above copyright and trademark notices and this permission notice shall
be included in all copies of one or more of the Font Software typefaces.

The Font Software may be modified, altered, or added to, and in particular
the designs of glyphs or characters in the Fonts may be modified and
additional glyphs or characters may be added to the Fonts, only if the fonts
are renamed to names not containing either the words "Bitstream" or the word
"Vera".

This License becomes null and void to the extent applicable to Fonts or Font
Software that has been modified and is distributed under the "Bitstream
Vera" names.

The Font Software may be sold as part of a larger software package but no
copy of one or more of the Font Software typefaces may be sold by itself.

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF COPYRIGHT, PATENT,
TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL BITSTREAM OR THE GNOME
FOUNDATION BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, INCLUDING
ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE
FONT SOFTWARE.

Except as contained in this notice, the names of Gnome, the Gnome
Foundation, and Bitstream Inc., shall not be used in advertising or
otherwise to promote the sale, use or other dealings in this Font Software
without prior written authorization from the Gnome Foundation or Bitstream
Inc., respectively. For further information, contact: fonts at gnome dot
org.

Arev Fonts Copyright
------------------------------

Copyright (c) 2006 by Tavmjong Bah. All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining
a copy of the fonts accompanying this license ("Fonts") and
associated documentation files (the "Font Software"), to reproduce
and distribute the modifications to the Bitstream Vera Font Software,
including without limitation the rights to use, copy, merge, publish,
distribute, and/or sell copies of the Font Software, and to permit
persons to whom the Font Software is furnished to do so, subject to
the following conditions:

The above copyright and trademark notices and this permission notice
shall be included in all copies of one or more of the Font Software
typefaces.

The Font Software may be modified, altered, or added to, and in
particular the designs of glyphs or characters in the Fonts may be
modified and additional glyphs or characters may be added to the
Fonts, only if the fonts are renamed to names not containing either
the words "Tavmjong Bah" or the word "Arev".

This License becomes null and void to the extent applicable to Fonts
or Font Software that has been modified and is distributed under the
"Tavmjong Bah Arev" names.

The Font Software may be sold as part of a larger software package but
no copy of one or more of the Font Software typefaces may be sold by
itself.

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL
TAVMJONG BAH BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.

Except as contained in this notice, the name of Tavmjong Bah shall not
be used in advertising or otherwise to promote the sale, use or other
dealings in this Font Software without prior written authorization
from Tavmjong Bah. For further information, contact: tavmjong @ free
. fr.

$Id: LICENSE 2133 2007-11-28 02:46:28Z lechimp $

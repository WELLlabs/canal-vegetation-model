"""
Classification helpers for training.py.

Mirrors the classification half of pipeline/common/utils.py. Keep the two in sync --
these thresholds are the project's blockage definition and are also relied on by
line_blockage.py, extract_features.py and export_production_pack.py.

The path helpers from pipeline/common/utils.py (get_project_root, get_data_dir,
get_alignment_path, ...) are deliberately NOT copied here: they derive the project
root as three directories above their own file, which is only correct while the module
lives at pipeline/common/. Anything needing those should import the canonical module.
"""

# Classification colors (BGR for OpenCV)
COLORS = {
    'clear': (0, 190, 0),
    'partial': (235, 205, 0),
    'moderate': (255, 140, 0),
    'blocked': (220, 20, 20),
    'full': (220, 20, 20),
}

# Status ranking for evaluation
RANK = {'clear': 0, 'partial': 1, 'blocked': 2, 'moderate': 1}


def classify_veg(veg_frac, water_frac=None):
    """Classify blockage from vegetation fraction."""
    if water_frac is not None and veg_frac > 0.55 and water_frac < 0.20:
        return 'blocked'
    if veg_frac > 0.55:
        return 'blocked'
    if veg_frac > 0.35:
        return 'partial'
    return 'clear'


def to_4class(c3, pct):
    """Convert 3-class to 4-class with percentage threshold."""
    if c3 == 'clear':
        return 'clear'
    if c3 == 'blocked':
        return 'blocked'
    return 'partial' if pct <= 30 else 'moderate'

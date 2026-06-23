# %%
from networkx.drawing import to_latex_raw

from data.synthetic_scms import diabetes, diabetes_breakfast
from data.real_world_scms import sachs_interventional

# %%
# Diabetes and Breakfast
diabetes_breakfast_scm = diabetes_breakfast()
print(to_latex_raw(
    diabetes_breakfast_scm.G,
    tikz_options="every node/.style={circle, draw}",
))

# %%
# Diabetes Risk
diabetes_risk_scm = diabetes()
print(to_latex_raw(
    diabetes_risk_scm.G,
    tikz_options="every node/.style={circle, draw}",
))

# %%
# Sachs et al.
sachs_scm = sachs_interventional()
# %%
default_draw_kwargs = {
    'node_color': '#ffffff',
    'edgecolors': '#000000',
    'linewidths': 1,
    'node_size': 100,
    'arrowsize': 4,
}
print(to_latex_raw(
    sachs_scm.G,
    tikz_options="every node/.style={circle, draw},font=\\small",
))

# %%

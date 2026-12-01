"""Launch the dashboard in biocentral_al_sim.dashboard.

Streamlit runs scripts rather than modules, so run this one:
    uv run streamlit run al_sim_dashboard.py
"""

from biocentral_al_sim.dashboard.app import run

run()

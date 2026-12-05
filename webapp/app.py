"""
CrackSense — Main Streamlit Entry Point (Phase 2).
Persistent sidebar navigation, Dark/Light theme toggle, multi-model inference,
and live Grad-CAM opacity exploration.
"""

from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp.styles import apply_theme
from webapp.utils import get_checkpoint_inventory
from webapp.sections.home_dashboard import render_home_dashboard
from webapp.sections.crack_detection import render_crack_detection_workspace
from webapp.sections.gradcam_studio import render_gradcam_studio
from webapp.sections.planned_sections import (
    render_benchmark_section,
    render_dam_monitoring_section,
    render_dataset_info_section,
    render_ndt_section,
    render_preventive_maintenance_section,
    render_report_section,
    render_segmentation_section,
)


st.set_page_config(
    page_title="Crack Sense | Dam Crack Detection & XAI",
    page_icon="🧱",
    layout="wide",
    initial_sidebar_state="auto",
)

NAV_SECTIONS = [
    "Home / Dashboard",
    "Crack Detection Workspace",
    "Explainable AI / Grad-CAM Studio",
    "Segmentation & Quantification",
    "Model Benchmark & Validation",
    "Dam Monitoring",
    "Preventive Maintenance",
    "NDT & Sensor Testing",
    "Inspection Report / PDF Export",
    "Dataset & Project Information",
]


def _navigate_to(section_name: str) -> None:
    st.session_state["nav_section"] = section_name
    st.rerun()


def main() -> None:
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Home / Dashboard"

    with st.sidebar:
        st.markdown("## 🧱 CRACK SENSE")
        st.caption("Explainable Deep Learning for Structural & Dam Crack Inspection")

        theme_mode = st.radio(
            "Interface Theme",
            ["Dark", "Light"],
            horizontal=True,
            key="ui_theme_mode",
        )
        palette = apply_theme(theme_mode)

        st.markdown("---")
        selected_section = st.radio(
            "Navigation",
            NAV_SECTIONS,
            key="nav_section",
        )

        st.markdown("---")
        st.markdown("**Model Status**")
        for row in get_checkpoint_inventory(include_metadata=False):
            if row["available_locally"]:
                st.caption(f"🟢 {row['model_name']} ({row['size_mb']} MB local)")
            elif row["release_configured"]:
                st.caption(f"🔵 {row['model_name']} (GitHub Release ready)")
            else:
                st.caption(f"🟡 {row['model_name']} (Release URL needed)")

        active_key = st.session_state.get("current_analysis_key")
        cached = st.session_state.get("analysis_cache", {})
        if active_key and active_key in cached:
            pred = cached[active_key]["prediction_result"]
            st.markdown("---")
            st.markdown("**Active Analysis**")
            st.caption(f"Model: {pred['model_name']}")
            st.caption(f"Result: {pred['predicted_class']} ({pred['confidence']:.2f}%)")

    if selected_section == "Home / Dashboard":
        render_home_dashboard(palette, _navigate_to)
    elif selected_section == "Crack Detection Workspace":
        render_crack_detection_workspace(palette)
    elif selected_section == "Explainable AI / Grad-CAM Studio":
        render_gradcam_studio(palette, _navigate_to)
    elif selected_section == "Segmentation & Quantification":
        render_segmentation_section()
    elif selected_section == "Model Benchmark & Validation":
        render_benchmark_section()
    elif selected_section == "Dam Monitoring":
        render_dam_monitoring_section()
    elif selected_section == "Preventive Maintenance":
        render_preventive_maintenance_section()
    elif selected_section == "NDT & Sensor Testing":
        render_ndt_section()
    elif selected_section == "Inspection Report / PDF Export":
        render_report_section()
    elif selected_section == "Dataset & Project Information":
        render_dataset_info_section()

    st.markdown(
        """
        <div class="cs-footer">
            CRACK SENSE | Automated Concrete Crack Detection, Explainable AI &amp; Structural Inspection Framework<br/>
            Experimental AI inspection-support system — predictions must be reviewed by qualified structural engineers.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

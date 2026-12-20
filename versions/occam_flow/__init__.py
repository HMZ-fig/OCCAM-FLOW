"""OCCAM-FLOW: Strictly Layered Self-Refuting World Model Architecture."""
from .layer1_axiom import axiom_core
from .layer2a_firewall import burst_gates, carriage_deferral, referee_probe
from .layer2b_induction import developmental_induction
from .layer3_organs import emergent_organs, meta_tower

__all__ = [
    "axiom_core",
    "burst_gates",
    "carriage_deferral",
    "developmental_induction",
    "emergent_organs",
    "meta_tower",
    "referee_probe",
]

"""PCB Defect Inspector."""

from .detector import InspectionResult, inspect_against_reference, inspect_image
from .models import PaDiMInspector, PatchCoreLite, PrototypeInspector
from .synthetic import DEFECT_TYPES, SyntheticPCB, generate_pcb

__all__ = [
    "DEFECT_TYPES",
    "InspectionResult",
    "PaDiMInspector",
    "PatchCoreLite",
    "PrototypeInspector",
    "SyntheticPCB",
    "generate_pcb",
    "inspect_against_reference",
    "inspect_image",
]

__version__ = "0.10.0"

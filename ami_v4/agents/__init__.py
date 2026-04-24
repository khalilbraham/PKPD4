from .evidence_retriever import EvidenceRetriever, Citation
from .residual_theorist import ResidualTheorist, TheoristVerdict
from .experimentalist import Experimentalist
from .falsifier import EnrichmentFalsifier
# Optional epistemologist (v4.1): identifiability checks. Stub placeholder.
from .epistemologist import Epistemologist

__all__ = [
    "EvidenceRetriever",
    "Citation",
    "ResidualTheorist",
    "TheoristVerdict",
    "Experimentalist",
    "EnrichmentFalsifier",
    "Epistemologist",
]

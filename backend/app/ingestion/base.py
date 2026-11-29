from abc import ABC,abstractmethod
from dataclasses import dataclass,field
from typing import List
from app.schemas import EvidenceUnit,ProcessingWarning
@dataclass
class ProcessorResult:
    evidence_units: List[EvidenceUnit]=field(default_factory=list)
    warnings: List[ProcessingWarning]=field(default_factory=list)
class ModalityProcessor(ABC):
    name:str="base"
    @abstractmethod
    def process(self,fp:str,doc_id:str)->ProcessorResult: ...
class ProcessorUnavailableError(RuntimeError): pass

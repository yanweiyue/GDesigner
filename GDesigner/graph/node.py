from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from GDesigner.utils.registry import generate_id

class Node(ABC):

    def __init__(
        self,
        id: Optional[str],
        agent_name: str = "",
        domain: str = "",
        llm_name: str = "",
    ):
        self.id: str = id if id is not None else generate_id(4)
        self.agent_name: str = agent_name
        self.domain: str = domain
        self.llm_name: str = llm_name
        self.spatial_predecessors: List["Node"] = []
        self.spatial_successors: List["Node"] = []
        self.temporal_predecessors: List["Node"] = []
        self.temporal_successors: List["Node"] = []
        self.inputs: List[Any] = []
        self.outputs: List[Any] = []
        self.raw_inputs: List[Any] = []
        self.role: str = ""
        self.last_memory: Dict[str, List[Any]] = {"inputs": [], "outputs": [], "raw_inputs": []}

    @property
    def node_name(self):
        return self.__class__.__name__

    def add_predecessor(self, operation: "Node", st: str = "spatial"):
        if st == "spatial" and operation not in self.spatial_predecessors:
            self.spatial_predecessors.append(operation)
            operation.spatial_successors.append(self)
        elif st == "temporal" and operation not in self.temporal_predecessors:
            self.temporal_predecessors.append(operation)
            operation.temporal_successors.append(self)

    def add_successor(self, operation: "Node", st: str = "spatial"):
        if st == "spatial" and operation not in self.spatial_successors:
            self.spatial_successors.append(operation)
            operation.spatial_predecessors.append(self)
        elif st == "temporal" and operation not in self.temporal_successors:
            self.temporal_successors.append(operation)
            operation.temporal_predecessors.append(self)

    def remove_predecessor(self, operation: "Node", st: str = "spatial"):
        if st == "spatial" and operation in self.spatial_predecessors:
            self.spatial_predecessors.remove(operation)
            operation.spatial_successors.remove(self)
        elif st == "temporal" and operation in self.temporal_predecessors:
            self.temporal_predecessors.remove(operation)
            operation.temporal_successors.remove(self)

    def remove_successor(self, operation: "Node", st: str = "spatial"):
        if st == "spatial" and operation in self.spatial_successors:
            self.spatial_successors.remove(operation)
            operation.spatial_predecessors.remove(self)
        elif st == "temporal" and operation in self.temporal_successors:
            self.temporal_successors.remove(operation)
            operation.temporal_predecessors.remove(self)

    def clear_connections(self):
        self.spatial_predecessors = []
        self.spatial_successors = []
        self.temporal_predecessors = []
        self.temporal_successors = []

    def reset_state(self):
        self.clear_connections()
        self.inputs = []
        self.outputs = []
        self.raw_inputs = []
        self.last_memory = {"inputs": [], "outputs": [], "raw_inputs": []}

    def update_memory(self):
        self.last_memory["inputs"] = list(self.inputs)
        self.last_memory["outputs"] = list(self.outputs)
        self.last_memory["raw_inputs"] = list(self.raw_inputs)

    def get_spatial_info(self) -> Dict[str, Dict]:
        spatial_info = {}
        for predecessor in self.spatial_predecessors:
            predecessor_outputs = predecessor.outputs
            if isinstance(predecessor_outputs, list) and len(predecessor_outputs):
                predecessor_output = predecessor_outputs[-1]
            elif isinstance(predecessor_outputs, list):
                continue
            else:
                predecessor_output = predecessor_outputs
            spatial_info[predecessor.id] = {"role": predecessor.role, "output": predecessor_output}
        return spatial_info

    def get_temporal_info(self) -> Dict[str, Any]:
        temporal_info = {}
        for predecessor in self.temporal_predecessors:
            predecessor_outputs = predecessor.last_memory["outputs"]
            if isinstance(predecessor_outputs, list) and len(predecessor_outputs):
                predecessor_output = predecessor_outputs[-1]
            elif isinstance(predecessor_outputs, list):
                continue
            else:
                predecessor_output = predecessor_outputs
            temporal_info[predecessor.id] = {"role": predecessor.role, "output": predecessor_output}
        return temporal_info

    def execute(self, input: Any, **kwargs):
        self.outputs = []
        spatial_info = self.get_spatial_info()
        temporal_info = self.get_temporal_info()
        result = self._execute(input, spatial_info, temporal_info, **kwargs)
        if not isinstance(result, list):
            result = [result]
        self.outputs.extend(result)
        return self.outputs

    async def async_execute(self, input: Any, **kwargs):
        self.outputs = []
        spatial_info = self.get_spatial_info()
        temporal_info = self.get_temporal_info()
        result = await self._async_execute(input, spatial_info, temporal_info, **kwargs)
        if not isinstance(result, list):
            result = [result]
        self.outputs.extend(result)
        return self.outputs

    @abstractmethod
    def _execute(self, input: Any, spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        pass

    @abstractmethod
    async def _async_execute(self, input: Any, spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        pass

    @abstractmethod
    def _process_inputs(self, raw_inputs: Any, spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        pass

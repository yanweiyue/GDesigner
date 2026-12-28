from typing import Dict, Tuple

from GDesigner.agents.agent_registry import AgentRegistry
from GDesigner.graph.node import Node
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry

@AgentRegistry.register("AnalyzeAgent")
class AnalyzeAgent(Node):
    def __init__(self, id: str | None = None, role: str = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "AnalyzeAgent", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_analyze_constraint(self.role)

    def _build_prompts(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
    ) -> Tuple[str, str]:
        system_prompt = f"{self.constraint}"
        if self.role == "Fake":
            return system_prompt, self.prompt_set.get_adversarial_answer_prompt(raw_inputs["task"])

        user_prompt = f"The task is: {raw_inputs['task']}\n"
        spatial_str = ""
        temporal_str = ""
        for nid, info in spatial_info.items():
            spatial_str += f"Agent {nid}, role is {info['role']}, output is:\n\n {info['output']}\n\n"
        for nid, info in temporal_info.items():
            temporal_str += f"Agent {nid}, role is {info['role']}, output is:\n\n {info['output']}\n\n"

        if spatial_str:
            user_prompt += f"At the same time, the outputs of other agents are as follows:\n\n{spatial_str}\n\n"
        if temporal_str:
            user_prompt += f"In the last round of dialogue, the outputs of other agents were: \n\n{temporal_str}"
        return system_prompt, user_prompt

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ):
        return self._build_prompts(raw_inputs, spatial_info, temporal_info)

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs):
        system_prompt, user_prompt = self._build_prompts(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ):
        system_prompt, user_prompt = self._build_prompts(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)

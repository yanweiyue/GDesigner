import asyncio
import copy
import random
from abc import ABC
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from GDesigner.agents.agent_registry import AgentRegistry
from GDesigner.gnn.vgae import GDesignerForwardOutput, GDesignerModel
from GDesigner.graph.node import Node
from GDesigner.llm.profile_embedding import get_sentence_embedding
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry
from GDesigner.utils.registry import generate_id

def _find_cycle_edges(adj: Dict[int, List[int]], rng: random.Random) -> Optional[List[Tuple[int, int]]]:
    state: Dict[int, int] = {u: 0 for u in adj}
    parent_edge: Dict[int, Optional[int]] = {}
    nodes = list(adj.keys())
    rng.shuffle(nodes)

    for start in nodes:
        if state[start] != 0:
            continue
        stack: List[Tuple[int, List[int], int]] = []
        nbrs = list(adj[start])
        rng.shuffle(nbrs)
        state[start] = 1
        parent_edge[start] = None
        stack.append((start, nbrs, 0))

        while stack:
            u, u_nbrs, idx = stack[-1]
            if idx < len(u_nbrs):
                stack[-1] = (u, u_nbrs, idx + 1)
                v = u_nbrs[idx]
                if state[v] == 1:
                    cycle = [(u, v)]
                    cur = u
                    while cur != v and cur is not None:
                        prev = parent_edge.get(cur)
                        if prev is None:
                            break
                        cycle.append((prev, cur))
                        cur = prev
                    return cycle
                if state[v] == 0:
                    state[v] = 1
                    parent_edge[v] = u
                    v_nbrs = list(adj[v])
                    rng.shuffle(v_nbrs)
                    stack.append((v, v_nbrs, 0))
            else:
                state[u] = 2
                stack.pop()
    return None

def dag_sampling_break_cycles(
    num_nodes: int,
    edges: List[Tuple[int, int]],
    rng: Optional[random.Random] = None,
) -> List[Tuple[int, int]]:
    if rng is None:
        rng = random
    adj: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
    edge_set = set()
    for u, v in edges:
        if u == v:
            continue
        if (u, v) not in edge_set:
            edge_set.add((u, v))
            adj[u].append(v)

    while True:
        cycle = _find_cycle_edges(adj, rng)
        if not cycle:
            break
        u_rm, v_rm = rng.choice(cycle)
        if v_rm in adj[u_rm]:
            adj[u_rm].remove(v_rm)
            edge_set.discard((u_rm, v_rm))

    return [(u, v) for u in range(num_nodes) for v in adj[u]]

def compute_reinforce_advantages(
    utilities: Sequence[float],
    num_samples_per_query: int = 1,
    ema_baseline: float = 0.5,
) -> Tuple[List[float], float]:
    vals = [float(u) for u in utilities]
    if not vals:
        return [], ema_baseline

    clamped_ema = min(0.9, max(0.1, float(ema_baseline)))
    advantages: List[float] = []

    if num_samples_per_query > 1 and len(vals) % num_samples_per_query == 0:
        for start in range(0, len(vals), num_samples_per_query):
            group = vals[start : start + num_samples_per_query]
            g_mean = sum(group) / len(group)
            if max(group) - min(group) > 1e-6:
                advantages.extend(u - g_mean for u in group)
            else:
                advantages.extend(u - clamped_ema for u in group)
    elif len(vals) > 1 and (max(vals) - min(vals) > 1e-6):
        b_mean = sum(vals) / len(vals)
        advantages = [u - b_mean for u in vals]
    else:
        advantages = [u - clamped_ema for u in vals]

    batch_mean = sum(vals) / len(vals)
    new_ema = 0.8 * ema_baseline + 0.2 * batch_mean
    return advantages, new_ema

class Graph(ABC):

    def __init__(
        self,
        domain: str,
        llm_name: Optional[str],
        agent_names: List[str],
        decision_method: str,
        optimized_spatial: bool = False,
        initial_spatial_probability: float = 0.5,
        fixed_spatial_masks: Optional[List[List[int]]] = None,
        optimized_temporal: bool = False,
        initial_temporal_probability: float = 0.5,
        fixed_temporal_masks: Optional[List[List[int]]] = None,
        node_kwargs: Optional[List[Dict]] = None,
        use_vgae: Optional[bool] = None,
        anchor_mode: str = "chain",
        hidden_dim: int = 64,
        latent_dim: int = 32,
        svd_rank: Optional[int] = None,
        tau: float = 0.5,
        beta_kl: float = 0.01,
        zeta: float = 0.1,
        eval_threshold: float = 0.5,
        normalize_frobenius: bool = True,
    ):
        n = len(agent_names)
        if fixed_spatial_masks is None:
            fixed_spatial_masks = [[1 if i != j else 0 for j in range(n)] for i in range(n)]
        if fixed_temporal_masks is None:
            fixed_temporal_masks = [[1 for _ in range(n)] for _ in range(n)]

        fixed_spatial_masks_t = torch.tensor(fixed_spatial_masks, dtype=torch.float32).reshape(-1)
        fixed_temporal_masks_t = torch.tensor(fixed_temporal_masks, dtype=torch.float32).reshape(-1)
        assert len(fixed_spatial_masks_t) == n * n, "The fixed_spatial_masks doesn't match the number of agents"
        assert len(fixed_temporal_masks_t) == n * n, "The fixed_temporal_masks doesn't match the number of agents"

        self.id: str = generate_id(4)
        self.domain: str = domain
        self.llm_name: str = llm_name or ""
        self.agent_names: List[str] = list(agent_names)
        self.decision_method: str = decision_method
        self.optimized_spatial: bool = optimized_spatial
        self.optimized_temporal: bool = optimized_temporal
        self.use_vgae: bool = optimized_spatial if use_vgae is None else bool(use_vgae)
        self.is_training: bool = bool(optimized_spatial or optimized_temporal)
        self.anchor_mode: str = anchor_mode
        self.tau: float = tau
        self.beta_kl: float = beta_kl
        self.zeta: float = zeta
        self.eval_threshold: float = eval_threshold
        self.normalize_frobenius: bool = bool(normalize_frobenius)

        self.decision_node: Node = AgentRegistry.get(
            decision_method, **{"domain": self.domain, "llm_name": self.llm_name}
        )
        self.nodes: Dict[str, Node] = {}
        self.node_ids: List[str] = []
        self.potential_spatial_edges: List[List[str]] = []
        self.potential_temporal_edges: List[List[str]] = []
        self.node_kwargs = [dict(kw) for kw in node_kwargs] if node_kwargs is not None else [{} for _ in agent_names]

        self.init_nodes()
        self.init_potential_edges()

        self.prompt_set = PromptSetRegistry.get(domain)
        self.anchor_adj: torch.Tensor = self.construct_adj_matrix(anchor_mode=anchor_mode)
        self.features: torch.Tensor = self.construct_features()

        self.model = GDesignerModel(
            num_nodes=self.num_nodes,
            in_dim=int(self.features.size(1)),
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            svd_rank=svd_rank,
        )
        self.gcn = self.model

        p_s = min(max(initial_spatial_probability, 1e-4), 1.0 - 1e-4)
        init_spatial_logit = float(np.log(p_s / (1.0 - p_s))) if (optimized_spatial and not self.use_vgae) else 10.0
        self.spatial_logits = torch.nn.Parameter(
            torch.full((len(self.potential_spatial_edges),), init_spatial_logit, dtype=torch.float32),
            requires_grad=bool(optimized_spatial and not self.use_vgae),
        )
        self.spatial_masks = torch.nn.Parameter(fixed_spatial_masks_t, requires_grad=False)

        p_t = min(max(initial_temporal_probability, 1e-4), 1.0 - 1e-4)
        init_temporal_logit = float(np.log(p_t / (1.0 - p_t))) if optimized_temporal else 10.0
        self.temporal_logits = torch.nn.Parameter(
            torch.full((len(self.potential_temporal_edges),), init_temporal_logit, dtype=torch.float32),
            requires_grad=optimized_temporal,
        )
        self.temporal_masks = torch.nn.Parameter(fixed_temporal_masks_t, requires_grad=False)

        self.last_aux_losses: Dict[str, torch.Tensor] = {}

    def eval_mode(self) -> None:
        self.is_training = False
        self.optimized_spatial = False
        self.optimized_temporal = False
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.spatial_logits.requires_grad_(False)
        self.temporal_logits.requires_grad_(False)

    def train_mode(self, optimized_spatial: bool = True, optimized_temporal: bool = False) -> None:
        self.is_training = bool(optimized_spatial or optimized_temporal)
        self.optimized_spatial = optimized_spatial
        self.optimized_temporal = optimized_temporal
        if self.use_vgae and optimized_spatial:
            self.model.train()
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.spatial_logits.requires_grad_(False)
        else:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.spatial_logits.requires_grad_(optimized_spatial)
        self.temporal_logits.requires_grad_(optimized_temporal)

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        params: List[torch.nn.Parameter] = []
        if self.use_vgae and self.optimized_spatial:
            for _, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                params.append(p)
        elif self.optimized_spatial and self.spatial_logits.requires_grad:
            params.append(self.spatial_logits)
        if self.optimized_temporal and self.temporal_logits.requires_grad:
            params.append(self.temporal_logits)
        return params

    def clone_for_execution(self) -> "Graph":
        clone = copy.copy(self)
        clone.nodes = {}
        clone.node_ids = []
        for nid in self.node_ids:
            node_copy = copy.copy(self.nodes[nid])
            node_copy.reset_state()
            clone.nodes[nid] = node_copy
            clone.node_ids.append(nid)
        clone.decision_node = copy.copy(self.decision_node)
        clone.decision_node.reset_state()
        clone.model = self.model
        clone.gcn = self.model
        clone.spatial_logits = self.spatial_logits
        clone.temporal_logits = self.temporal_logits
        clone.spatial_masks = self.spatial_masks
        clone.temporal_masks = self.temporal_masks
        clone.last_aux_losses = {}
        return clone

    def construct_adj_matrix(self, anchor_mode: str = "chain") -> torch.Tensor:
        n = self.num_nodes
        adj = torch.zeros((n, n), dtype=torch.float32)
        if n <= 1:
            return adj

        mode = (anchor_mode or "chain").lower()
        if mode == "chain":
            for i in range(n - 1):
                adj[i, i + 1] = 1.0
            return adj
        if mode == "star":
            for i in range(1, n):
                adj[0, i] = 1.0
            return adj
        if mode == "tree":
            for i in range(n):
                if 2 * i + 1 < n:
                    adj[i, 2 * i + 1] = 1.0
                if 2 * i + 2 < n:
                    adj[i, 2 * i + 2] = 1.0
            return adj
        if mode == "complete":
            adj = torch.ones((n, n), dtype=torch.float32) - torch.eye(n, dtype=torch.float32)
            return adj
        if mode == "role":
            role_connect = self.prompt_set.get_role_connection() if hasattr(self.prompt_set, "get_role_connection") else []
            role_to_ids: Dict[str, List[int]] = {}
            for i, nid in enumerate(self.node_ids):
                role = self.nodes[nid].role
                role_to_ids.setdefault(role, []).append(i)
            for src_role, dst_role in role_connect:
                for u in role_to_ids.get(src_role, []):
                    for v in role_to_ids.get(dst_role, []):
                        if u != v:
                            adj[u, v] = 1.0
            if adj.sum().item() == 0:
                for i in range(n - 1):
                    adj[i, i + 1] = 1.0
            return adj

        for i in range(n - 1):
            adj[i, i + 1] = 1.0
        return adj

    def construct_features(self) -> torch.Tensor:
        feats = []
        for nid in self.node_ids:
            role = self.nodes[nid].role
            desc = (
                self.prompt_set.get_description(role)
                if hasattr(self.prompt_set, "get_description")
                else role
            )
            plugin = (
                self.prompt_set.get_plugin_info(role)
                if hasattr(self.prompt_set, "get_plugin_info")
                else "Plugin: None"
            )
            profile_text = f"Base: {self.llm_name}. Role: {role}. {desc} {plugin}"
            feats.append(get_sentence_embedding(profile_text))
        if not feats:
            return torch.zeros((0, 384), dtype=torch.float32)
        return torch.tensor(np.stack(feats, axis=0), dtype=torch.float32)

    def get_task_embedding(self, query: str) -> torch.Tensor:
        return torch.tensor(get_sentence_embedding(query), dtype=torch.float32)

    @property
    def spatial_adj_matrix(self) -> np.ndarray:
        n = len(self.node_ids)
        matrix = np.zeros((n, n), dtype=np.float32)
        for i, node1_id in enumerate(self.node_ids):
            succ = set(self.nodes[node1_id].spatial_successors)
            for j, node2_id in enumerate(self.node_ids):
                if self.nodes[node2_id] in succ:
                    matrix[i, j] = 1.0
        return matrix

    @property
    def temporal_adj_matrix(self) -> np.ndarray:
        n = len(self.node_ids)
        matrix = np.zeros((n, n), dtype=np.float32)
        for i, node1_id in enumerate(self.node_ids):
            succ = set(self.nodes[node1_id].temporal_successors)
            for j, node2_id in enumerate(self.node_ids):
                if self.nodes[node2_id] in succ:
                    matrix[i, j] = 1.0
        return matrix

    @property
    def inter_agent_spatial_edges(self) -> int:
        agent_id_set = set(self.nodes.keys())
        return sum(
            1
            for node in self.nodes.values()
            for succ in node.spatial_successors
            if succ.id in agent_id_set
        )

    @property
    def spatial_topology_signature(self) -> Tuple[Tuple[int, int], ...]:
        id_to_idx = {nid: idx for idx, nid in enumerate(self.node_ids)}
        edges: List[Tuple[int, int]] = []
        for idx, nid in enumerate(self.node_ids):
            for succ in self.nodes[nid].spatial_successors:
                if succ.id in id_to_idx:
                    edges.append((idx, id_to_idx[succ.id]))
        edges.sort()
        return tuple(edges)

    @property
    def num_edges(self) -> int:
        return sum(len(node.spatial_successors) for node in self.nodes.values())

    @property
    def num_temporal_edges(self) -> int:
        return sum(len(node.temporal_successors) for node in self.nodes.values())

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def find_node(self, id: str) -> Node:
        if id in self.nodes:
            return self.nodes[id]
        raise KeyError(f"Node not found: {id} among {list(self.nodes.keys())}")

    def add_node(self, node: Node) -> Node:
        node_id = node.id if node.id is not None else generate_id(4)
        while node_id in self.nodes:
            node_id = generate_id(4)
        node.id = node_id
        self.nodes[node_id] = node
        self.node_ids.append(node_id)
        return node

    def init_nodes(self) -> None:
        for agent_name, raw_kwargs in zip(self.agent_names, self.node_kwargs):
            if agent_name in AgentRegistry.registry:
                kwargs = dict(raw_kwargs)
                kwargs["domain"] = self.domain
                kwargs["llm_name"] = self.llm_name
                agent_instance = AgentRegistry.get(agent_name, **kwargs)
                self.add_node(agent_instance)

    def init_potential_edges(self) -> None:
        self.potential_spatial_edges = []
        self.potential_temporal_edges = []
        for node1_id in self.node_ids:
            for node2_id in self.node_ids:
                self.potential_spatial_edges.append([node1_id, node2_id])
                self.potential_temporal_edges.append([node1_id, node2_id])

    def clear_spatial_connection(self) -> None:
        for node in self.nodes.values():
            node.spatial_predecessors = []
            node.spatial_successors = []
        self.decision_node.spatial_predecessors = []
        self.decision_node.spatial_successors = []

    def clear_temporal_connection(self) -> None:
        for node in self.nodes.values():
            node.temporal_predecessors = []
            node.temporal_successors = []

    def connect_decision_node(self, last_node_id: Optional[str] = None) -> None:
        for node_id in self.node_ids:
            if last_node_id is None or last_node_id == node_id:
                self.nodes[node_id].add_successor(self.decision_node, "spatial")

    def decode_query_topology(self, query: str) -> GDesignerForwardOutput:
        device = next(self.model.parameters()).device
        task_emb = self.get_task_embedding(query).to(device=device)
        agent_feats = self.features.to(device=device)
        anchor = self.anchor_adj.to(device=device)

        if self.is_training and self.optimized_spatial:
            return self.model(
                agent_features=agent_feats,
                task_feature=task_emb,
                anchor_adj=anchor,
                tau=self.tau,
                beta_kl=self.beta_kl,
                zeta=self.zeta,
                normalize_frobenius=self.normalize_frobenius,
            )
        with torch.no_grad():
            self.model.eval()
            return self.model(
                agent_features=agent_feats,
                task_feature=task_emb,
                anchor_adj=anchor,
                tau=self.tau,
                beta_kl=self.beta_kl,
                zeta=self.zeta,
                normalize_frobenius=self.normalize_frobenius,
            )

    def construct_spatial_connection_from_probs(
        self,
        probs: torch.Tensor,
        deterministic: bool = False,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        self.clear_spatial_connection()
        n = self.num_nodes
        device = probs.device
        log_probs: List[torch.Tensor] = [torch.tensor(0.0, device=device)]
        candidate_edges: List[Tuple[int, int]] = []
        edge_lp_map: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        eff_thresh = self.eval_threshold if threshold is None else threshold
        mask_2d = self.spatial_masks.view(n, n)

        for i in range(n):
            for j in range(n):
                if i == j or mask_2d[i, j].item() == 0.0:
                    continue
                p_ij = torch.clamp(probs[i, j], 1e-6, 1.0 - 1e-6)
                if deterministic:
                    selected = bool(p_ij.item() > eff_thresh)
                else:
                    selected = bool(torch.rand(1, device=device).item() < p_ij.item())

                if selected:
                    candidate_edges.append((i, j))
                    if not deterministic:
                        edge_lp_map[(i, j)] = (torch.log(p_ij), torch.log(1.0 - p_ij))
                elif not deterministic:
                    log_probs.append(torch.log(1.0 - p_ij))

        rng = random.Random(42) if deterministic else None
        dag_edges = dag_sampling_break_cycles(n, candidate_edges, rng=rng)
        dag_edge_set = set(dag_edges)

        if not deterministic:
            for edge_pair, (lp_on, lp_off) in edge_lp_map.items():
                log_probs.append(lp_on if edge_pair in dag_edge_set else lp_off)

        for i, j in dag_edges:
            self.nodes[self.node_ids[i]].add_successor(self.nodes[self.node_ids[j]], "spatial")

        return torch.sum(torch.stack(log_probs))

    def construct_spatial_connection(
        self,
        temperature: float = 1.0,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        self.clear_spatial_connection()
        n = self.num_nodes
        device = self.spatial_logits.device
        log_probs: List[torch.Tensor] = [torch.tensor(0.0, device=device)]
        candidate_edges: List[Tuple[int, int]] = []
        edge_lp_map: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

        for idx, (edge_logit, edge_mask) in enumerate(zip(self.spatial_logits, self.spatial_masks)):
            i, j = divmod(idx, n)
            if i == j or edge_mask.item() == 0.0:
                continue
            if not self.optimized_spatial:
                candidate_edges.append((i, j))
                continue

            edge_prob = torch.clamp(torch.sigmoid(edge_logit / max(temperature, 1e-4)), 1e-6, 1.0 - 1e-6)
            if threshold is not None:
                selected = bool(edge_prob.item() > threshold)
            else:
                selected = bool(torch.rand(1, device=device).item() < edge_prob.item())

            if selected:
                candidate_edges.append((i, j))
                edge_lp_map[(i, j)] = (torch.log(edge_prob), torch.log(1.0 - edge_prob))
            else:
                log_probs.append(torch.log(1.0 - edge_prob))

        dag_edges = dag_sampling_break_cycles(n, candidate_edges)
        dag_edge_set = set(dag_edges)

        if self.optimized_spatial:
            for edge_pair, (lp_on, lp_off) in edge_lp_map.items():
                log_probs.append(lp_on if edge_pair in dag_edge_set else lp_off)

        for i, j in dag_edges:
            self.nodes[self.node_ids[i]].add_successor(self.nodes[self.node_ids[j]], "spatial")

        return torch.sum(torch.stack(log_probs))

    def construct_temporal_connection(
        self,
        round: int = 0,
        temperature: float = 1.0,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        self.clear_temporal_connection()
        n = self.num_nodes
        device = self.temporal_logits.device
        log_probs: List[torch.Tensor] = [torch.tensor(0.0, device=device)]
        if round == 0:
            return torch.sum(torch.stack(log_probs))

        for idx, (edge_logit, edge_mask) in enumerate(zip(self.temporal_logits, self.temporal_masks)):
            i, j = divmod(idx, n)
            if edge_mask.item() == 0.0:
                continue
            out_node = self.nodes[self.node_ids[i]]
            in_node = self.nodes[self.node_ids[j]]
            if not self.optimized_temporal:
                out_node.add_successor(in_node, "temporal")
                continue

            edge_prob = torch.clamp(torch.sigmoid(edge_logit / max(temperature, 1e-4)), 1e-6, 1.0 - 1e-6)
            if threshold is not None:
                selected = bool(edge_prob.item() > threshold)
            else:
                selected = bool(torch.rand(1, device=device).item() < edge_prob.item())

            if selected:
                out_node.add_successor(in_node, "temporal")
                log_probs.append(torch.log(edge_prob))
            else:
                log_probs.append(torch.log(1.0 - edge_prob))

        return torch.sum(torch.stack(log_probs))

    async def _execute_node_async(self, node_id: str, input: Dict[str, str], max_tries: int, max_time: int) -> None:
        last_err: Optional[Exception] = None
        for _ in range(max_tries):
            try:
                await asyncio.wait_for(self.nodes[node_id].async_execute(input), timeout=max_time)
                return
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            self.nodes[node_id].outputs = [f"Error during execution of node {node_id}: {last_err}"]

    async def arun(
        self,
        input: Dict[str, str],
        num_rounds: int = 3,
        max_tries: int = 3,
        max_time: int = 600,
        aggregate_mode: str = "all connected",
    ) -> Tuple[List[Any], torch.Tensor]:
        device = next(self.model.parameters()).device
        log_probs = torch.tensor(0.0, device=device)
        last_node_id: Optional[str] = None
        self.last_aux_losses = {
            "kl_loss": torch.tensor(0.0, device=device),
            "anchor_loss": torch.tensor(0.0, device=device),
            "sparse_loss": torch.tensor(0.0, device=device),
        }

        vgae_out: Optional[GDesignerForwardOutput] = None
        if self.use_vgae:
            vgae_out = self.decode_query_topology(input["task"])
            self.last_aux_losses = {
                "kl_loss": vgae_out.kl_loss,
                "anchor_loss": vgae_out.anchor_loss,
                "sparse_loss": vgae_out.sparse_loss,
            }
            log_probs = log_probs + self.construct_spatial_connection_from_probs(
                probs=vgae_out.probs,
                deterministic=not (self.is_training and self.optimized_spatial),
            )

        for r in range(num_rounds):
            if not self.use_vgae:
                log_probs = log_probs + self.construct_spatial_connection()
            log_probs = log_probs + self.construct_temporal_connection(r)

            in_degree = {node_id: len(node.spatial_predecessors) for node_id, node in self.nodes.items()}
            zero_in_degree_queue = [node_id for node_id in self.node_ids if in_degree[node_id] == 0]

            while zero_in_degree_queue:
                current_wave = list(zero_in_degree_queue)
                zero_in_degree_queue = []
                await asyncio.gather(
                    *(self._execute_node_async(nid, input, max_tries, max_time) for nid in current_wave)
                )
                for current_node_id in current_wave:
                    last_node_id = current_node_id
                    for successor in self.nodes[current_node_id].spatial_successors:
                        if successor.id not in self.nodes:
                            continue
                        in_degree[successor.id] -= 1
                        if in_degree[successor.id] == 0:
                            zero_in_degree_queue.append(successor.id)

            self.update_memory()

        if aggregate_mode == "all connected":
            self.connect_decision_node()
        elif aggregate_mode == "last connected":
            self.connect_decision_node(last_node_id=last_node_id)
        await asyncio.wait_for(self.decision_node.async_execute(input), timeout=max_time)
        final_answers = self.decision_node.outputs
        if len(final_answers) == 0:
            final_answers.append("No answer of the decision node")
        return final_answers, log_probs

    def run(
        self,
        inputs: Any,
        num_rounds: int = 3,
        max_tries: int = 3,
        max_time: int = 600,
        aggregate_mode: str = "all connected",
    ) -> Tuple[List[Any], torch.Tensor]:
        return asyncio.run(
            self.arun(
                input=inputs,
                num_rounds=num_rounds,
                max_tries=max_tries,
                max_time=max_time,
                aggregate_mode=aggregate_mode,
            )
        )

    def update_memory(self) -> None:
        for node in self.nodes.values():
            node.update_memory()

    def check_cycle(self, new_node: Node, target_nodes: set) -> bool:
        if new_node in target_nodes:
            return True
        for successor in new_node.spatial_successors:
            if self.check_cycle(successor, target_nodes):
                return True
        return False

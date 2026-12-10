
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, Linear


class NUTMEG(nn.Module):
    """
    General heterogeneous NUTMEG.

    Each layer runs edge-level attention for every edge type, applies a learned
    relation-level weight over the relations that point to the same destination
    node type, and updates the destination embeddings. After the last layer,
    every target node type is scored node by node (one MLP per type). The
    scores of all target types are concatenated and classified.

    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        num_targets: dict,
        *,
        node_types,
        edge_types,
        target_node_types,
        num_layers: int = 2,
        heads: int = 1,
        dropout: float = 0.0,
        per_target_hidden: int = None,
        target_global_ids: dict = None,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"

        self.H = int(hidden_dim)
        self.C = int(num_classes)
        self.node_types = [str(t) for t in node_types]
        self.edge_types = [tuple(str(x) for x in et) for et in edge_types]
        self.target_types = [str(t) for t in target_node_types]
        self.num_layers = int(num_layers)

        for t in self.target_types:
            if t not in self.node_types:
                raise ValueError(f"Target node type {t!r} not in node_types")
            if t not in num_targets:
                raise ValueError(f"num_targets missing for target type {t!r}")

        self.G = {t: int(num_targets[t]) for t in self.target_types}
        self.offsets, off = {}, 0
        for t in self.target_types:
            self.offsets[t] = off
            off += self.G[t]
        self.G_total = off

        per_head = self.H // heads
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        self.proj_in = nn.ModuleDict({t: Linear(-1, self.H, bias=False) for t in self.node_types})

        self.convs = nn.ModuleList([
            nn.ModuleDict({
                str(et): GATConv(
                    (-1, -1), per_head, heads=heads, concat=True,
                    add_self_loops=False, dropout=dropout, aggr="mean",
                )
                for et in self.edge_types
            })
            for _ in range(self.num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.ModuleDict({t: nn.LayerNorm(self.H) for t in self.node_types})
            for _ in range(self.num_layers)
        ])

        self.in_edges = {t: [] for t in self.node_types}
        for et in self.edge_types:
            self.in_edges[et[2]].append(et)
        self.edge_pos = {
            dst: {et: i for i, et in enumerate(ets)} for dst, ets in self.in_edges.items()
        }

        self.relation_logits = nn.ParameterDict({
            dst: nn.Parameter(torch.zeros(self.num_layers, len(ets)))
            for dst, ets in self.in_edges.items() if ets
        })

        self.gid_slot = {t: i for i, t in enumerate(self.target_types)}
        for t, i in self.gid_slot.items():
            gids = None if target_global_ids is None else target_global_ids.get(t)
            if gids is not None:
                tg = torch.as_tensor(gids, dtype=torch.long)
                if tg.numel() != self.G[t]:
                    raise ValueError(f"target_global_ids[{t!r}] has {tg.numel()} entries, expected {self.G[t]}")
                order = torch.argsort(tg)
                self.register_buffer(f"gid_sorted_{i}", tg[order])
                self.register_buffer(f"gid_local_{i}", order)
            else:
                self.register_buffer(f"gid_sorted_{i}", torch.empty(0, dtype=torch.long))
                self.register_buffer(f"gid_local_{i}", torch.empty(0, dtype=torch.long))

        if per_target_hidden is None:
            per_target_hidden = max(8, self.H // 2)

        in_dim = self.H + 1
        self.scorers = nn.ModuleDict({
            t: nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, int(per_target_hidden), bias=True),
                nn.ELU(),
                nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity(),
                nn.Linear(int(per_target_hidden), 1, bias=True),
            )
            for t in self.target_types
        })

        # Classifier over all target nodes: [G_total] -> [C].
        self.classifier = Linear(self.G_total, self.C, bias=True)

    @staticmethod
    def _dense_scatter_embeddings(x, b, gidx, B, G):
        H = x.size(1)
        out_flat = x.new_zeros(B * G * H)
        base = b * (G * H) + gidx * H
        ch = torch.arange(H, device=x.device).view(1, H)
        idx = base.unsqueeze(1) + ch
        out_flat.index_add_(0, idx.reshape(-1), x.reshape(-1))
        return out_flat.view(B, G, H)

    def _resolve_target_indices(self, data, t, n_nodes, device):
        kept_idx = getattr(data[t], "kept_idx", None)
        if kept_idx is not None:
            return kept_idx.long()

        i = self.gid_slot[t]
        sorted_ids = getattr(self, f"gid_sorted_{i}")
        local = getattr(self, f"gid_local_{i}")
        gid = getattr(data[t], "global_id", None)
        if gid is not None and sorted_ids.numel() > 0:
            gid = gid.to(sorted_ids.device)
            pos = torch.searchsorted(sorted_ids, gid).clamp(max=sorted_ids.numel() - 1)
            if not torch.equal(sorted_ids[pos], gid):
                raise ValueError(f"Some {t!r} global_id values are not in target_global_ids")
            return local[pos].long()

        return torch.arange(n_nodes, device=device, dtype=torch.long)

    def _num_graphs(self, data):
        try:
            n = getattr(data, "num_graphs", None)
            if n is not None:
                return int(n)
        except Exception:
            pass
        best = 0
        for t in data.node_types:
            b = getattr(data[t], "batch", None)
            if b is not None and b.numel():
                best = max(best, int(b.max().item()) + 1)
        return max(best, 1)

    def forward(self, data):
        h = {}
        for t in data.node_types:
            x = data[t].x.float()
            h[t] = self.proj_in[str(t)](x) if x.size(0) else x.new_zeros((0, self.H))

        edge_attn, relation_attn = {}, {}

        for layer_idx in range(self.num_layers):
            messages = {}

            for et in self.edge_types:
                src, rel, dst = et
                if src not in data.node_types or dst not in data.node_types:
                    continue
                if data[src].num_nodes == 0 or data[dst].num_nodes == 0:
                    continue

                ei = data[src, rel, dst].edge_index
                if ei.numel() == 0:
                    continue

                msg, (ei_out, alpha) = self.convs[layer_idx][str(et)](
                    (h[src], h[dst]), ei, return_attention_weights=True
                )
                messages.setdefault(dst, {})[et] = msg
                edge_attn[f"L{layer_idx}:{src}-[{rel}]->{dst}"] = {
                    "edge_index": ei_out,
                    "alpha": alpha,
                }

            for dst, et_msgs in messages.items():
                if h[dst].size(0) == 0:
                    continue

                ets = list(et_msgs.keys())
                idxs = [self.edge_pos[dst][et] for et in ets]
                beta = torch.softmax(self.relation_logits[dst][layer_idx, idxs], dim=0)

                msg = torch.stack(
                    [beta[i] * et_msgs[et] for i, et in enumerate(ets)], dim=0
                ).sum(dim=0)

                h[dst] = self.drop(self.act(self.norms[layer_idx][dst](msg + h[dst])))

                relation_attn[f"L{layer_idx}:{dst}"] = {
                    str(et): float(beta[i].detach().cpu()) for i, et in enumerate(ets)
                }

        B = self._num_graphs(data)
        device = next(self.parameters()).device

        scores_parts = []
        aligned_d, presence_d, aligned_in_d = {}, {}, {}

        for t in self.target_types:
            G = self.G[t]

            if t not in h or h[t].size(0) == 0:
                scores_parts.append(torch.zeros(B, G, device=device))
                presence_d[t] = torch.zeros(B, G, device=device)
                continue

            target_x = h[t]
            tb = getattr(data[t], "batch", None)
            if tb is None or tb.numel() == 0:
                tb = torch.zeros(target_x.size(0), dtype=torch.long, device=target_x.device)

            is_target = getattr(data[t], "is_target", None)
            if is_target is not None and is_target.view(-1).bool().any():
                mask = is_target.view(-1).bool()
            else:
                mask = torch.ones(target_x.size(0), dtype=torch.bool, device=target_x.device)

            gidx_all = self._resolve_target_indices(data, t, target_x.size(0), target_x.device)
            gidx = gidx_all[mask].long()
            assert gidx.numel() == 0 or (gidx.min() >= 0 and gidx.max() < G), \
                f"kept_idx out of range for {t!r}"

            aligned = self._dense_scatter_embeddings(target_x[mask], tb[mask], gidx, B, G)
            presence = (aligned.abs().sum(dim=-1) > 0).float()
            aligned_in = torch.cat([aligned, presence.unsqueeze(-1)], dim=-1)

            s = self.scorers[t](aligned_in).squeeze(-1) * presence
            scores_parts.append(s)

            aligned_d[t], presence_d[t], aligned_in_d[t] = aligned, presence, aligned_in

        scores = torch.cat(scores_parts, dim=1)
        logits = self.classifier(scores)

        attn = {"edge": edge_attn, "relation": relation_attn}
        pack = {
            "aligned": aligned_d,
            "presence": presence_d,
            "aligned_in": aligned_in_d,
            "offsets": dict(self.offsets),
        }

        return logits, scores, attn, pack

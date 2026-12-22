"""Hierarchical scorer extracted from the experiment implementation."""

from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F


class BaseNetwork(nn.Module):
    def __init__(
        self, input_size, hidden_sizes, output_size, dropout_rates=None, use_skip=False
    ):
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one layer size")

        if dropout_rates is None:
            dropout_rates = [0.1, 0.1]

        self.use_skip = use_skip
        self.input_layer = nn.Linear(input_size, hidden_sizes[0])
        self.input_dropout = nn.Dropout(dropout_rates[0])
        self.hidden_layers = nn.ModuleList(
            nn.Linear(hidden_sizes[i], hidden_sizes[i + 1])
            for i in range(len(hidden_sizes) - 1)
        )
        self.hidden_dropouts = nn.ModuleList(
            nn.Dropout(dropout_rates[1]) for _ in range(len(hidden_sizes) - 1)
        )
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)

        if self.use_skip:
            if hidden_sizes[0] == hidden_sizes[-1]:
                self.skip_projection = nn.Identity()
            else:
                self.skip_projection = nn.Linear(
                    hidden_sizes[0], hidden_sizes[-1], bias=False
                )
        else:
            self.skip_projection = None

    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = self.input_dropout(x)
        residual = x

        for hidden_layer, dropout in zip(self.hidden_layers, self.hidden_dropouts):
            x = F.relu(hidden_layer(x))
            x = dropout(x)

        if self.use_skip:
            x = x + self.skip_projection(residual)

        return self.output_layer(x)


class PaperConcatEncoder(nn.Module):
    """Project each input through its own MLP, then integrate the gated outputs."""

    def __init__(
        self,
        input_size,
        hidden_sizes,
        output_size,
        num_inputs,
        dropout_rates=None,
        use_skip=False,
        use_gates=True,
    ):
        super().__init__()
        if num_inputs <= 0:
            raise ValueError("num_inputs must be positive")
        self.num_inputs = num_inputs
        self.use_gates = bool(use_gates)
        self.experts = nn.ModuleList(
            BaseNetwork(
                input_size,
                hidden_sizes,
                output_size,
                dropout_rates,
                use_skip,
            )
            for _ in range(num_inputs)
        )
        self.gate = (
            nn.Linear(input_size * num_inputs, num_inputs)
            if num_inputs > 1 and self.use_gates
            else None
        )
        self.integration = nn.Linear(output_size * num_inputs, output_size)
        self.integration_dropout = nn.Dropout(
            dropout_rates[1] if dropout_rates is not None else 0.1
        )
        self.expert_weights = None

    def forward(self, *input_embeddings):
        if len(input_embeddings) != self.num_inputs:
            raise ValueError(
                f"Expected {self.num_inputs} input embeddings, "
                f"received {len(input_embeddings)}"
            )

        block_outputs = [
            expert(embedding)
            for expert, embedding in zip(self.experts, input_embeddings)
        ]
        if self.gate is None and self.use_gates:
            gate_scores = torch.ones(
                input_embeddings[0].size(0),
                1,
                device=input_embeddings[0].device,
                dtype=input_embeddings[0].dtype,
            )
        elif self.gate is None:
            gate_scores = torch.full(
                (input_embeddings[0].size(0), self.num_inputs),
                1.0 / self.num_inputs,
                device=input_embeddings[0].device,
                dtype=input_embeddings[0].dtype,
            )
        else:
            gate_scores = torch.softmax(
                self.gate(torch.cat(input_embeddings, dim=1)),
                dim=1,
            )
        self.expert_weights = gate_scores

        # Uniform weights recover an unweighted concatenation.
        scaled_outputs = [
            output * (gate_scores[:, index : index + 1] * self.num_inputs)
            for index, output in enumerate(block_outputs)
        ]
        integrated = F.relu(self.integration(torch.cat(scaled_outputs, dim=1)))
        return self.integration_dropout(integrated)


class PaperConcatScorer(nn.Module):
    """Map stage vectors to a score distribution via an integrated representation."""

    def __init__(
        self,
        embedding_dim,
        hidden_sizes,
        num_classes,
        num_inputs,
        dropout_rates=None,
        use_skip=False,
        use_gates=True,
    ):
        super().__init__()
        self.num_inputs = num_inputs
        self.encoder = PaperConcatEncoder(
            input_size=embedding_dim,
            hidden_sizes=hidden_sizes,
            output_size=embedding_dim,
            num_inputs=num_inputs,
            dropout_rates=dropout_rates,
            use_skip=use_skip,
            use_gates=use_gates,
        )
        # Retain the original checkpoint key alias.
        self.gate = self.encoder.gate
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.expert_weights = None
        self.last_pooled_embedding = None

    def forward(self, input_embeddings):
        if len(input_embeddings) != self.num_inputs:
            raise ValueError(
                f"Expected {self.num_inputs} input embeddings, "
                f"received {len(input_embeddings)}"
            )
        pooled = self.encoder(*input_embeddings)
        self.expert_weights = self.encoder.expert_weights
        self.last_pooled_embedding = pooled
        return self.classifier(pooled)


class StageWeightedPool(nn.Module):
    """Softmax-weight a variable number of embeddings into one stage vector."""

    def __init__(self, embedding_dim, num_inputs, use_gates=True):
        super().__init__()
        if num_inputs <= 0:
            raise ValueError("num_inputs must be positive")
        self.num_inputs = num_inputs
        self.use_gates = bool(use_gates)
        self.gate = (
            nn.Linear(embedding_dim * num_inputs, num_inputs)
            if num_inputs > 1 and self.use_gates
            else None
        )
        self.expert_weights = None

    def forward(self, input_embeddings):
        if len(input_embeddings) != self.num_inputs:
            raise ValueError(
                f"Expected {self.num_inputs} stage inputs, "
                f"received {len(input_embeddings)}"
            )
        stacked = torch.stack(input_embeddings, dim=1)
        if self.gate is None and self.use_gates:
            weights = torch.ones(
                stacked.size(0),
                1,
                device=stacked.device,
                dtype=stacked.dtype,
            )
        elif self.gate is None:
            weights = torch.full(
                (stacked.size(0), self.num_inputs),
                1.0 / self.num_inputs,
                device=stacked.device,
                dtype=stacked.dtype,
            )
        else:
            weights = torch.softmax(
                self.gate(torch.cat(input_embeddings, dim=1)),
                dim=1,
            )
        self.expert_weights = weights
        return torch.sum(weights.unsqueeze(-1) * stacked, dim=1)


class PaperHierarchicalScorer(nn.Module):
    """Pool E1, E2 and E3 separately, then combine their stage vectors."""

    def __init__(
        self,
        embedding_dim,
        hidden_sizes,
        num_classes,
        num_inputs,
        stage_counts,
        dropout_rates=None,
        use_skip=False,
        use_gates=True,
    ):
        super().__init__()
        self.num_inputs = num_inputs
        self.stage_counts = tuple(int(count) for count in stage_counts)
        if not self.stage_counts or any(count <= 0 for count in self.stage_counts):
            raise ValueError("stage_counts must contain positive integers")
        if sum(self.stage_counts) != num_inputs:
            raise ValueError("stage_counts must sum to num_inputs")

        self.stage_pools = nn.ModuleList(
            StageWeightedPool(embedding_dim, count) for count in self.stage_counts
        )
        self.stage_scorer = PaperConcatScorer(
            embedding_dim=embedding_dim,
            hidden_sizes=hidden_sizes,
            num_classes=num_classes,
            num_inputs=len(self.stage_counts),
            dropout_rates=dropout_rates,
            use_skip=use_skip,
            use_gates=use_gates,
        )
        # Compatibility aliases used by existing checkpoint and visualization
        # paths. ``expert_weights`` represents the active (last) stage, e.g.
        # heterogeneous weights for the full model.
        self.gate = self.stage_scorer.gate
        self.expert_weights = None
        self.stage_input_weights = None
        self.stage_weights = None
        self.last_stage_vectors = None
        self.last_pooled_embedding = None

    def forward(self, input_embeddings):
        if len(input_embeddings) != self.num_inputs:
            raise ValueError(
                f"Expected {self.num_inputs} input embeddings, "
                f"received {len(input_embeddings)}"
            )
        stage_embeddings = []
        offset = 0
        for pool, count in zip(self.stage_pools, self.stage_counts):
            stage_embeddings.append(pool(input_embeddings[offset : offset + count]))
            offset += count
        logits = self.stage_scorer(stage_embeddings)
        self.last_stage_vectors = list(stage_embeddings)
        self.stage_input_weights = [pool.expert_weights for pool in self.stage_pools]
        self.expert_weights = self.stage_input_weights[-1]
        self.stage_weights = self.stage_scorer.expert_weights
        self.last_pooled_embedding = self.stage_scorer.last_pooled_embedding
        return logits


class CrossAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.query_linear = nn.Linear(embedding_dim, embedding_dim)
        self.key_linear = nn.Linear(embedding_dim, embedding_dim)
        self.value_linear = nn.Linear(embedding_dim, embedding_dim)
        self.attention_weights = None

    def forward(self, query_state, key_value_states):
        query = self.query_linear(query_state).unsqueeze(1)
        if key_value_states.dim() == 2:
            key_value_states = key_value_states.unsqueeze(1)

        key = self.key_linear(key_value_states)
        value = self.value_linear(key_value_states)

        scores = torch.matmul(query, key.transpose(-2, -1)) / (
            query_state.size(-1) ** 0.5
        )
        attention_weights = torch.softmax(scores, dim=-1)
        self.attention_weights = attention_weights.squeeze(1)
        return torch.matmul(attention_weights, value).squeeze(1)


class RelationProcessor(nn.Module):
    def __init__(self, embedding_dim, output_dim, use_skip=False):
        super().__init__()
        self.attention = CrossAttention(embedding_dim)
        self.relation_projection = nn.Linear(embedding_dim, output_dim)
        self.use_skip = use_skip

    def forward(self, source_embedding, context_embeddings):
        relation_embedding = self.attention(source_embedding, context_embeddings)
        if self.use_skip:
            relation_embedding = relation_embedding + source_embedding
        return self.relation_projection(relation_embedding)


class HeterogeneousEncoder(nn.Module):
    """One two-key attention block per unordered dimension pair."""

    def __init__(self, embedding_dim, num_groups):
        super().__init__()
        self.relation_specs = list(combinations(range(num_groups), 2))
        self.relation_processors = nn.ModuleList(
            RelationProcessor(embedding_dim, embedding_dim) for _ in self.relation_specs
        )

    def forward(self, group_outputs):
        stacked = torch.stack(group_outputs, dim=1)
        outputs = []
        for processor, (left, right) in zip(
            self.relation_processors, self.relation_specs
        ):
            pair_context = stacked[:, [left, right], :]
            outputs.append(processor(pair_context.mean(dim=1), pair_context))
        return outputs


class EssayScorer(nn.Module):
    """Active paper_hierarchical path of the experiment scorer, without warm-up.

    A trait-specific head selects its own E1, the parent E2 and incident E3s.
    The training driver encodes essays separately, passing a dict of [B, H] tensors.
    """

    def __init__(
        self,
        embedding_dim,
        hidden_sizes,
        num_classes,
        groups,
        dropout,
        stage="m4",
        target="total_score",
    ):
        super().__init__()
        self.groups = groups
        names = [name for group in groups for name in group]
        if len(groups) != 3 or not all(groups) or len(set(names)) != len(names):
            raise ValueError("Expected three nonempty, disjoint groups")
        if stage not in ("m1", "m2", "m3", "m4"):
            raise ValueError(f"Unknown stage: {stage}")
        if target != "total_score" and target not in names:
            raise ValueError(f"Unknown trait: {target}")
        self.target = target
        self.parent = next((i for i, g in enumerate(groups) if target in g), None)
        self.traits = names if self.parent is None else [target]
        counts = [len(self.traits)]
        rates = [dropout, dropout]
        self.trait_groups = nn.ModuleList()
        self.heterogeneous_encoder = None
        if stage != "m1":
            self.trait_groups = nn.ModuleList(
                PaperConcatEncoder(
                    embedding_dim, hidden_sizes, embedding_dim, len(group), rates
                )
                for group in groups
            )
            counts.append(len(groups) if self.parent is None else 1)
        if stage in ("m3", "m4"):
            self.heterogeneous_encoder = HeterogeneousEncoder(
                embedding_dim, len(groups)
            )
            self.pair_indices = [
                i
                for i, pair in enumerate(self.heterogeneous_encoder.relation_specs)
                if self.parent is None or self.parent in pair
            ]
            counts.append(len(self.pair_indices))
        head = PaperHierarchicalScorer(
            embedding_dim, hidden_sizes, num_classes, sum(counts), counts, rates
        )
        if self.heterogeneous_encoder is None:
            self.baseline_scorer = head
        else:
            self.relation_scorer = head

    def forward(self, embeddings):
        inputs = [embeddings[name] for name in self.traits]
        dimensions = [
            block(*(embeddings[name] for name in group))
            for block, group in zip(self.trait_groups, self.groups)
        ]
        if dimensions:
            inputs.extend(
                dimensions if self.parent is None else [dimensions[self.parent]]
            )
        if self.heterogeneous_encoder is not None:
            relations = self.heterogeneous_encoder(dimensions)
            inputs.extend(relations[i] for i in self.pair_indices)
            logits = self.relation_scorer(inputs)
        else:
            logits = self.baseline_scorer(inputs)
        return logits, torch.cat(inputs, dim=1)

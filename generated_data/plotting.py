
SAVE_FIG = True

CHUNK_SIZE = 2727
DATASET = "superconductivity"
CORR = "chatterjee"

import os
import pandas as pd
from matplotlib import pyplot as plt

drifting_df = pd.read_csv(f"generated_data/{DATASET}_{CORR}_drifting_feature.csv")
gene_data_df = pd.read_csv(f"generated_data/{DATASET}_{CORR}.csv")

drifting_data = drifting_df[drifting_df.columns[-1]]
drifting_feature_name = drifting_df.columns[-1]
label_data = gene_data_df[gene_data_df.columns[-1]]
label_feature_name = gene_data_df.columns[-1]



# %%
import numpy as np
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerTuple

chunks = ['concept 1', 'incremental', 'concept 2',
          'gradual', 'concept 3', 'incremental', 'concept 4',
          'concept 5', 'concept 2', 'gradual', 'concept 1']

transition_types = {'gradual', 'incremental'}

# Assign a unique color to each distinct concept (in order of first appearance)
unique_concepts = list(dict.fromkeys(c for c in chunks if c not in transition_types))
cmap = plt.get_cmap("Set2")
concept_colors = {name: np.array(cmap(i)) for i, name in enumerate(unique_concepts)}

x = np.arange(len(drifting_data))
chunk_indices = x // CHUNK_SIZE
num_chunks = chunk_indices.max() + 1

fig, ax = plt.subplots(figsize=(20, 5))

seen_concepts = set()
legend_handles = []

for chunk_id in range(num_chunks):
    mask = chunk_indices == chunk_id
    x_chunk = x[mask]
    y_chunk = drifting_data.values[mask]
    chunk_name = chunks[chunk_id]

    if chunk_name not in transition_types:
        color = concept_colors[chunk_name]
        label = chunk_name if chunk_name not in seen_concepts else f"recurrent {chunk_name}"
        seen_concepts.add(chunk_name)
        ax.scatter(x_chunk, y_chunk, s=1, color=color)
        legend_handles.append(mpatches.Patch(color=color, label=label))

    elif chunk_name == 'gradual':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        mixed_color = (prev_color + next_color) / 2
        ax.scatter(x_chunk, y_chunk, s=1, color=mixed_color)
        legend_handles.append(mpatches.Patch(color=mixed_color, label="gradual drift"))

    elif chunk_name == 'incremental':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        n = len(x_chunk)
        t = np.linspace(0, 1, n).reshape(-1, 1)
        point_colors = (1 - t) * prev_color + t * next_color
        ax.scatter(x_chunk, y_chunk, s=1, c=point_colors)

ax.set_xlabel("# Instance")
ax.set_ylabel(f"Drifting Feature: {drifting_feature_name}")
ax.set_title(f"Drifting Feature Over Time for Generated SCD Dataset with Chatterjee Correlation")
ax.legend(
    handles=legend_handles,
    labels=[h[0].get_label() if isinstance(h, tuple) else h.get_label() for h in legend_handles],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    markerscale=5,
    # title="Chunk",
)
if SAVE_FIG:
    os.makedirs('plots', exist_ok=True)
    fig.savefig(f'plots/{DATASET}_{CORR}_drifting_feature.pdf', dpi=300, bbox_inches='tight')
plt.show()


# %%
fig, ax = plt.subplots(figsize=(20, 5))

seen_concepts = set()
legend_handles = []

for chunk_id in range(num_chunks):
    mask = chunk_indices == chunk_id
    x_chunk = x[mask]
    y_chunk = label_data.values[mask]
    chunk_name = chunks[chunk_id]

    if chunk_name not in transition_types:
        color = concept_colors[chunk_name]
        label = chunk_name if chunk_name not in seen_concepts else f"recurrent {chunk_name}"
        seen_concepts.add(chunk_name)
        ax.scatter(x_chunk, y_chunk, s=1, color=color)
        legend_handles.append(mpatches.Patch(color=color, label=label))

    elif chunk_name == 'gradual':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        mixed_color = (prev_color + next_color) / 2
        ax.scatter(x_chunk, y_chunk, s=1, color=mixed_color)
        legend_handles.append(mpatches.Patch(color=mixed_color, label="gradual drift"))

    elif chunk_name == 'incremental':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        t = np.linspace(0, 1, len(x_chunk)).reshape(-1, 1)
        ax.scatter(x_chunk, y_chunk, s=1, c=(1 - t) * prev_color + t * next_color)

ax.set_xlabel("# Instance")
ax.set_ylabel(f'Labels: {label_feature_name}')
ax.set_title(f"Label Over Time for Generated SCD Dataset with Chatterjee Correlation")
ax.legend(
    handles=legend_handles,
    labels=[h[0].get_label() if isinstance(h, tuple) else h.get_label() for h in legend_handles],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    markerscale=5,
    # title="Chunk",
)
if SAVE_FIG:
    fig.savefig(f'plots/{DATASET}_{CORR}_label.pdf', dpi=300, bbox_inches='tight')
plt.show()


# %%
CHUNK_SIZE = 2727
DATASET = "superconductivity"
CORR = "shapley"

import pandas as pd
from matplotlib import pyplot as plt

drifting_df = pd.read_csv(f"generated_data/{DATASET}_{CORR}_drifting_feature.csv")
gene_data_df = pd.read_csv(f"generated_data/{DATASET}_{CORR}.csv")

drifting_data = drifting_df[drifting_df.columns[-1]]
drifting_feature_name = drifting_df.columns[-1]
label_data = gene_data_df[gene_data_df.columns[-1]]
label_feature_name = gene_data_df.columns[-1]



# %%
import numpy as np
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerTuple

chunks = ['concept 1', 'incremental', 'concept 2', 'incremental',
          'concept 3', 'concept 4',
          'gradual', 'concept 5', 'gradual', 'concept 2', 'concept 1']

transition_types = {'gradual', 'incremental'}

# Assign a unique color to each distinct concept (in order of first appearance)
unique_concepts = list(dict.fromkeys(c for c in chunks if c not in transition_types))
cmap = plt.get_cmap("Set2")
concept_colors = {name: np.array(cmap(i*2)) for i, name in enumerate(unique_concepts)}

x = np.arange(len(drifting_data))
chunk_indices = x // CHUNK_SIZE
num_chunks = chunk_indices.max() + 1

fig, ax = plt.subplots(figsize=(20, 5))

seen_concepts = set()
legend_handles = []

for chunk_id in range(num_chunks):
    mask = chunk_indices == chunk_id
    x_chunk = x[mask]
    y_chunk = drifting_data.values[mask]
    chunk_name = chunks[chunk_id]

    if chunk_name not in transition_types:
        color = concept_colors[chunk_name]
        label = chunk_name if chunk_name not in seen_concepts else f"recurrent {chunk_name}"
        seen_concepts.add(chunk_name)
        ax.scatter(x_chunk, y_chunk, s=1, color=color)
        legend_handles.append(mpatches.Patch(color=color, label=label))

    elif chunk_name == 'gradual':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        mixed_color = (prev_color + next_color) / 2
        ax.scatter(x_chunk, y_chunk, s=1, color=mixed_color)
        legend_handles.append(mpatches.Patch(color=mixed_color, label="gradual drift"))

    elif chunk_name == 'incremental':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        n = len(x_chunk)
        t = np.linspace(0, 1, n).reshape(-1, 1)
        point_colors = (1 - t) * prev_color + t * next_color
        ax.scatter(x_chunk, y_chunk, s=1, c=point_colors)

ax.set_xlabel("# Instance")
ax.set_ylabel(f"Drifting Feature: {drifting_feature_name}")
ax.set_title(f"Drifting Feature Over Time for Generated SCD Dataset with Shapley Score")
ax.legend(
    handles=legend_handles,
    labels=[h[0].get_label() if isinstance(h, tuple) else h.get_label() for h in legend_handles],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    markerscale=5,
    # title="Chunk",
)
if SAVE_FIG:
    os.makedirs('plots', exist_ok=True)
    fig.savefig(f'plots/{DATASET}_{CORR}_drifting_feature.pdf', dpi=300, bbox_inches='tight')
plt.show()


# %%
fig, ax = plt.subplots(figsize=(20, 5))

seen_concepts = set()
legend_handles = []

for chunk_id in range(num_chunks):
    mask = chunk_indices == chunk_id
    x_chunk = x[mask]
    y_chunk = label_data.values[mask]
    chunk_name = chunks[chunk_id]

    if chunk_name not in transition_types:
        color = concept_colors[chunk_name]
        label = chunk_name if chunk_name not in seen_concepts else f"recurrent {chunk_name}"
        seen_concepts.add(chunk_name)
        ax.scatter(x_chunk, y_chunk, s=1, color=color)
        legend_handles.append(mpatches.Patch(color=color, label=label))

    elif chunk_name == 'gradual':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        mixed_color = (prev_color + next_color) / 2
        ax.scatter(x_chunk, y_chunk, s=1, color=mixed_color)
        legend_handles.append(mpatches.Patch(color=mixed_color, label="gradual drift"))

    elif chunk_name == 'incremental':
        prev_color = concept_colors[chunks[chunk_id - 1]]
        next_color = concept_colors[chunks[chunk_id + 1]]
        t = np.linspace(0, 1, len(x_chunk)).reshape(-1, 1)
        ax.scatter(x_chunk, y_chunk, s=1, c=(1 - t) * prev_color + t * next_color)

ax.set_xlabel("# Instance")
ax.set_ylabel(f'Labels: {label_feature_name}')
ax.set_title(f"Label Over Time for Generated SCD Dataset with Shapley Score")
ax.legend(
    handles=legend_handles,
    labels=[h[0].get_label() if isinstance(h, tuple) else h.get_label() for h in legend_handles],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    markerscale=5,
    # title="Chunk",
)
if SAVE_FIG:
    fig.savefig(f'plots/{DATASET}_{CORR}_label.pdf', dpi=300, bbox_inches='tight')
plt.show()
"""Bibliographic networks: coupling, co-citation, direct citation, collaboration.

Shared, type-agnostic machinery lives in :mod:`.common`; each network type
contributes only its similarity-matrix builder and a thin ``build_*`` compose
function.
"""

from pysyrev.core.networks.common import (
    NetworkResult,
    backbone_edges,
    cluster_terms,
    community_topic_crosstab,
    force_layout,
    leiden_communities,
    reference_sets,
)
from pysyrev.core.networks.coupling import build_coupling, salton_coupling
from pysyrev.core.networks.cocitation import (
    build_cocitation,
    cluster_profiles,
    cocitation_matrix,
    frequent_references,
    reference_texts,
)
from pysyrev.core.networks.connectivity import (
    configuration_null,
    inter_cluster_matrix,
    inter_cluster_enrichment,
    internal_support,
    corpus_baseline,
    coupling_inout,
    groups_from_labels,
)
from pysyrev.core.networks.citation import (
    CitationResult,
    MainPathResult,
    build_citation,
    flow_profiles,
    historiograph_nodes,
    main_path,
    citation_flows,
    quasi_independence,
)
from pysyrev.core.networks.actor_topics import (
    ActorTopics,
    actor_topics,
    group_topics,
)
from pysyrev.core.networks.collaboration import (
    actor_frame,
    build_collaboration,
    collaboration_matrix,
    collaboration_summary,
    rank_actors,
)
from pysyrev.core.networks.plotting import plot_historiograph, plot_network
# The matrix panels moved to the report-wide figure module; re-exported here so
# the networks package keeps offering the figures its analyses feed.
from pysyrev.core.report.figures import (plot_connectivity_matrix,
                                         plot_crosstab_heatmap)

__all__ = [
    "NetworkResult",
    "reference_sets",
    "leiden_communities",
    "force_layout",
    "backbone_edges",
    "cluster_terms",
    "community_topic_crosstab",
    "plot_network",
    "plot_historiograph",
    "salton_coupling",
    "build_coupling",
    "cocitation_matrix",
    "frequent_references",
    "build_cocitation",
    "reference_texts",
    "cluster_profiles",
    "configuration_null",
    "inter_cluster_matrix",
    "inter_cluster_enrichment",
    "internal_support",
    "corpus_baseline",
    "coupling_inout",
    "groups_from_labels",
    "CitationResult",
    "build_citation",
    "citation_flows",
    "quasi_independence",
    "flow_profiles",
    "historiograph_nodes",
    "MainPathResult",
    "main_path",
    "ActorTopics",
    "actor_topics",
    "group_topics",
    "actor_frame",
    "rank_actors",
    "collaboration_matrix",
    "build_collaboration",
    "collaboration_summary",
    "plot_connectivity_matrix",
    "plot_crosstab_heatmap",
]

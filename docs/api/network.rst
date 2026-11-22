Bibliographic networks
======================

Bibliographic coupling, co-citation and direct citation are no longer a pipeline stage:
they are recomputed from the reviewed corpus' references while the report is
generated, and rendered as panels of the ``topic_report`` section. The functions
below are the building blocks, usable on their own from a notebook.

Both network types share the same machinery — a similarity matrix, Leiden
communities, a force layout and a backbone of the strongest edges — and differ
only in what the matrix counts: shared *references* for coupling, shared
*citers* for co-citation. Direct citation is apart: a directed link from a
corpus document to a corpus document it cites, read along time and topics
rather than clustered.

Result bundle
-------------

.. autoclass:: pysyrev.core.networks.NetworkResult
   :members:
   :show-inheritance:

Bibliographic coupling
----------------------

.. autofunction:: pysyrev.core.networks.build_coupling
.. autofunction:: pysyrev.core.networks.salton_coupling

Co-citation
-----------

.. autofunction:: pysyrev.core.networks.build_cocitation
.. autofunction:: pysyrev.core.networks.cocitation_matrix
.. autofunction:: pysyrev.core.networks.frequent_references
.. autofunction:: pysyrev.core.networks.reference_texts
.. autofunction:: pysyrev.core.networks.cluster_profiles

Direct citation
---------------

.. autoclass:: pysyrev.core.networks.CitationResult
   :members:

.. autofunction:: pysyrev.core.networks.build_citation
.. autofunction:: pysyrev.core.networks.topic_citation_flows
.. autofunction:: pysyrev.core.networks.flow_profiles
.. autofunction:: pysyrev.core.networks.historiograph_nodes

.. autoclass:: pysyrev.core.networks.MainPathResult
   :members:

.. autofunction:: pysyrev.core.networks.main_path

Shared machinery
----------------

.. autofunction:: pysyrev.core.networks.reference_sets
.. autofunction:: pysyrev.core.networks.leiden_communities
.. autofunction:: pysyrev.core.networks.force_layout
.. autofunction:: pysyrev.core.networks.backbone_edges
.. autofunction:: pysyrev.core.networks.cluster_terms
.. autofunction:: pysyrev.core.networks.community_topic_crosstab

Inter-community connectivity
----------------------------

.. autofunction:: pysyrev.core.networks.inter_cluster_matrix
.. autofunction:: pysyrev.core.networks.configuration_null
.. autofunction:: pysyrev.core.networks.inter_cluster_enrichment
.. autofunction:: pysyrev.core.networks.internal_support
.. autofunction:: pysyrev.core.networks.corpus_baseline
.. autofunction:: pysyrev.core.networks.coupling_inout
.. autofunction:: pysyrev.core.networks.groups_from_labels

Figures
-------

.. autofunction:: pysyrev.core.networks.plot_network
.. autofunction:: pysyrev.core.networks.plot_historiograph
.. autofunction:: pysyrev.core.networks.plot_connectivity_matrix
.. autofunction:: pysyrev.core.networks.plot_crosstab_heatmap

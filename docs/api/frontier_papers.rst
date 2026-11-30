Frontier papers
===============

.. automodule:: pysyrev.core.frontier_papers
   :no-members:

The report's *Frontier papers* section runs :func:`find_frontier_papers` — see
``topic_report.sections.frontier_papers`` in the
:doc:`configuration reference <../configuration>`.

.. autofunction:: pysyrev.core.frontier_papers.find_frontier_papers
.. autoclass:: pysyrev.core.frontier_papers.FrontierResult

Metrics
-------

.. automodule:: pysyrev.core.frontier_papers.metrics
   :no-members:

.. autoclass:: pysyrev.core.frontier_papers.metrics.MetricParams
.. autofunction:: pysyrev.core.frontier_papers.metrics.frontier_metrics
.. autofunction:: pysyrev.core.frontier_papers.metrics.disruption
.. autofunction:: pysyrev.core.frontier_papers.citations.global_disruption

Selection
---------

.. autoclass:: pysyrev.core.frontier_papers.selection.SelectionParams
.. autofunction:: pysyrev.core.frontier_papers.selection.select_candidates

LLM verification
----------------

.. automodule:: pysyrev.core.frontier_papers.verification
   :no-members:

.. autofunction:: pysyrev.core.frontier_papers.verification.verify_candidates
.. autofunction:: pysyrev.core.frontier_papers.verification.evidence_found

OpenAlex records
----------------

.. autofunction:: pysyrev.core.frontier_papers.works.fetch_works
.. autofunction:: pysyrev.core.frontier_papers.works.fetch_background

Sleeping beauties
=================

.. automodule:: pysyrev.core.sleeping_beauty
   :no-members:

The report's *Sleeping beauties* section is built on these functions — see
``topic_report.sections.sleeping_beauties`` in the
:doc:`configuration reference <../configuration>`. They work on their own,
on any set of citation histories.

The coefficient
---------------

.. autoclass:: pysyrev.core.sleeping_beauty.Beauty
.. autofunction:: pysyrev.core.sleeping_beauty.beauty_coefficient
.. autofunction:: pysyrev.core.sleeping_beauty.citation_series

Detection
---------

.. autofunction:: pysyrev.core.sleeping_beauty.sleeping_beauties

Citation histories
------------------

.. autofunction:: pysyrev.core.sleeping_beauty.local_citation_history
.. autoclass:: pysyrev.core.sleeping_beauty.CitedWork
.. autofunction:: pysyrev.core.sleeping_beauty.fetch_citation_history_openalex

Duplicate records
-----------------

.. autofunction:: pysyrev.core.sleeping_beauty.duplicate_groups
.. autofunction:: pysyrev.core.sleeping_beauty.merge_histories

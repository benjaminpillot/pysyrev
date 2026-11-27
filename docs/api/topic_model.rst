Topic model
===========

.. autoclass:: pysyrev.TopicModel
   :members:
   :show-inheritance:

Kept embeddings
---------------

Every run keeps the vectors its documents were embedded into — the very ones
UMAP and the topics were built on — in ``<run_dir>/embeddings/``:

- ``embeddings.npy`` — one ``float32`` row per document that survived the
  cleaning;
- ``meta.json`` — the sentence-transformer model, the document ids (row
  order), the vector size, and a SHA-256 of the encoded (cleaned) texts.

They are read back only when the model and the texts still match, so a vector
never stands for another text. A run made before they were kept has them
computed again, once, on first use.

.. code-block:: python

   from pysyrev.core.embeddings import load_embeddings, load_or_compute_embeddings

   vectors, ids = load_embeddings(run_dir)                  # as kept, or None
   vectors, ids = load_or_compute_embeddings(               # older run: encoded once
       run_dir, dataset, "allenai/specter2_base")

The same is available per sentence (the title, then each sentence of the
abstract), in ``embeddings/sentences/``, for analyses that need more than one
vector per paper.

.. automodule:: pysyrev.core.embeddings
   :no-members:

.. autofunction:: pysyrev.core.embeddings.save_embeddings
.. autofunction:: pysyrev.core.embeddings.load_embeddings
.. autofunction:: pysyrev.core.embeddings.load_or_compute_embeddings
.. autofunction:: pysyrev.core.embeddings.load_or_compute_sentence_embeddings
.. autofunction:: pysyrev.core.embeddings.split_sentences

TopicReport
-----------

.. autoclass:: pysyrev.TopicReport
   :members:
   :show-inheritance:

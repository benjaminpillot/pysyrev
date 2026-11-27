"""Document (and sentence) embeddings kept on disk by the topic-model stage."""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from pysyrev.core import embeddings as emb


class TestEmbeddings:
    def _dataset(self):
        return pd.DataFrame({
            "id": ["W1", "W2", "W3"],
            "title": ["Solar cooking in rural households",
                      "Energy services and decent living standards",
                      "Agent-based models of the energy transition"],
            "abstract": ["We study the adoption of solar cookers in villages.",
                         "Decent living requires a minimum of energy services.",
                         "Agents decide on investments in a changing market."],
        })

    def test_round_trip(self, tmp_path):
        v = np.arange(6, dtype=float).reshape(3, 2)
        emb.save_embeddings(str(tmp_path), v, ["a", "b", "c"], "m", ["x", "y", "z"])
        got, ids = emb.load_embeddings(str(tmp_path), "m", ["x", "y", "z"])
        assert ids == ["a", "b", "c"] and got.dtype == np.float32
        assert np.allclose(got, v)

    @pytest.mark.parametrize("model, texts", [("other", ["x", "y", "z"]),
                                              ("m", ["x", "y", "CHANGED"])])
    def test_stale_vectors_are_refused(self, tmp_path, model, texts):
        emb.save_embeddings(str(tmp_path), np.zeros((3, 2)), ["a", "b", "c"], "m",
                            ["x", "y", "z"])
        assert emb.load_embeddings(str(tmp_path), model, texts) is None

    def test_absent(self, tmp_path):
        assert emb.load_embeddings(str(tmp_path)) is None

    def test_computed_once_then_read(self, tmp_path):
        calls = []

        def encode(docs):
            calls.append(len(docs))
            return np.ones((len(docs), 4))

        df = self._dataset()
        v1, ids1 = emb.load_or_compute_embeddings(str(tmp_path), df, "m", encode=encode,
                                                  show_progress=False)
        v2, ids2 = emb.load_or_compute_embeddings(str(tmp_path), df, "m", encode=encode,
                                                  show_progress=False)
        assert calls == [len(ids1)] and ids1 == ids2 and np.allclose(v1, v2)
        assert set(ids1) <= {"W1", "W2", "W3"}
        # Another model: computed again.
        emb.load_or_compute_embeddings(str(tmp_path), df, "m2", encode=encode,
                                       show_progress=False)
        assert len(calls) == 2


class TestSentences:
    def test_split(self):
        t = ("Energy services matter. We combine surveys, e.g. the DHS, with models "
             "(Fig. 2) for 75 countries. As Rao et al. 2019 showed, J. Smith agrees! "
             "\"Decent living\" is defined.")
        assert emb.split_sentences(t) == [
            "Energy services matter.",
            "We combine surveys, e.g. the DHS, with models (Fig. 2) for 75 countries.",
            "As Rao et al. 2019 showed, J. Smith agrees!", "\"Decent living\" is defined."]
        assert emb.split_sentences(None) == [] and emb.split_sentences("  ") == []

    def test_computed_once_then_read(self, tmp_path):
        calls = []

        def encode(docs):
            calls.append(list(docs))
            return np.ones((len(docs), 4))

        df = pd.DataFrame({
            "id": ["W1", "W2"],
            "title": ["Solar cookers and household air pollution in villages", ""],
            "abstract": ["We study the adoption of solar cookers in rural villages. "
                         "Ok. Adoption depends on income, fuel prices and cooking habits.",
                         None]})
        v, owners, raw = emb.load_or_compute_sentence_embeddings(
            str(tmp_path), df, "m", encode=encode, show_progress=False)
        # The title and two sentences of W1; "Ok." is too short; W2 has nothing.
        assert owners == ["W1", "W1", "W1"] and len(v) == 3
        assert raw[0].startswith("Solar cookers") and "Ok." not in raw
        emb.load_or_compute_sentence_embeddings(str(tmp_path), df, "m", encode=encode,
                                                show_progress=False)
        assert len(calls) == 1
        # Kept apart from the documents' own vectors.
        assert emb.load_embeddings(str(tmp_path)) is None


class TestTopicModelRun:
    """The topic stage writes the very vectors it fed to UMAP."""

    def _model(self, tmp_path, encode):
        from pysyrev.topic_model import TopicModel
        bertopic = mock.Mock(transformer_model="some/model")
        bertopic.embedding_model.encode.side_effect = encode
        return TopicModel(
            doc_dataset=None, allow_abbrev=False, distance="euclidean",
            bertopic_model=bertopic, topic_distribution=mock.Mock(),
            nr_repr_docs=3, export_dir=str(tmp_path), n_neighbors=[5],
            n_components=[3], min_topic_size_range=[2, 3], run_name="run")

    def _dataset(self):
        return pd.DataFrame({"id": ["W1", "W2", "W3"], "title": ["a", "b", "c"],
                             "abstract": ["x", "y", "z"]})

    def test_run_keeps_the_embeddings(self, tmp_path):
        vectors = np.arange(8, dtype=float).reshape(2, 4)
        model = self._model(tmp_path, lambda docs, **kw: vectors)
        # W2 does not survive the cleaning: the ids must follow the survivors.
        with mock.patch.object(type(model), "_clean_dataset",
                               return_value=(["clean one", "clean three"], [0, 2])), \
             mock.patch("pysyrev.topic_model.topic_modeling") as fit:
            model.run(self._dataset(), show_progress=False)
        assert fit.call_args.args[4] is vectors
        got, ids = emb.load_embeddings(str(tmp_path / "run"), "some/model",
                                       ["clean one", "clean three"])
        assert ids == ["W1", "W3"]
        assert np.allclose(got, vectors) and got.dtype == np.float32

    def test_a_failed_write_does_not_stop_the_run(self, tmp_path, capsys):
        model = self._model(tmp_path, lambda docs, **kw: np.zeros((2, 4)))
        with mock.patch.object(type(model), "_clean_dataset",
                               return_value=(["a", "b"], [0, 1])), \
             mock.patch("pysyrev.topic_model.topic_modeling") as fit, \
             mock.patch("pysyrev.core.embeddings.save_embeddings",
                        side_effect=OSError("disk full")):
            model.run(self._dataset(), show_progress=False)
        assert fit.called
        assert "embeddings not kept" in capsys.readouterr().out

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class RerankResult:
    corpus_id: int
    score: float
    text: str


class CrossEncoderModel(ABC):
    """
    Abstract base class for cross encoder models.

    This class defines a blueprint for implementing cross encoder models with a consistent interface for
    loading and retrieving the model.

    Attributes:
        model_name (str): The name of the model.
        model (Any): The loaded model instance.
    """

    def __init__(self, model_name: str) -> None:
        """
        Initializes an CrossEncoderModel instance.

        Args:
            model_name (str): The name of the model to be loaded.
        """
        self.model_name: str = model_name
        self.model: Any = self.load()

    @abstractmethod
    def load(self) -> Any:
        """
        Abstract method to load the cross encoder model.

        This method must be implemented by any concrete subclass to define the loading process
        for the specific model.

        Returns:
            Any: The loaded model instance.
        """
        pass

    def get_model(self) -> CrossEncoderModel:
        """
        Retrieves the loaded cross encoder model.

        Returns:
            Any: The loaded model instance.
        """
        return self.model

    @abstractmethod
    def predict(self, query: str, documents: List[str], top_k: int) -> List[str]:
        """
        Re-ranks the given documents against the query and returns the top_k most relevant.

        Args:
            query (str): The input query.
            documents (List[str]): The list of document texts to rank.
            top_k (int): The number of top results to return.

        Returns:
            List[str]: The top_k re-ranked document texts.
        """
        pass

    def predict_with_details(
        self, query: str, documents: List[str], top_k: int
    ) -> List[RerankResult]:
        """
        Re-ranks documents and returns detailed results including corpus_id and score.

        This method preserves the original index (corpus_id) and relevance score,
        which is essential for:
        - Retaining original document metadata after reranking
        - Using true scores for subsequent optimization (deduplication, sorting)

        Args:
            query (str): The input query.
            documents (List[str]): The list of document texts to rank.
            top_k (int): The number of top results to return.

        Returns:
            List[RerankResult]: List of rerank results with corpus_id, score, and text.
                corpus_id is the original index in the input documents list.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement predict_with_details"
        )

from abc import ABC, abstractmethod


class InferenceBackend(ABC):

    @abstractmethod
    def start(self, config):
        pass

    @abstractmethod
    def generate(self, requests):
        pass

    @abstractmethod
    def get_metrics(self):
        pass

    @abstractmethod
    def shutdown(self):
        pass